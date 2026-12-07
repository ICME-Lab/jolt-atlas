#include "shake.cuh"
#include <cuda_profiler_api.h>

#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

using bitz_cuda::GkrPlan;
using bitz_cuda::GkrState;
using bitz_cuda::ShakeLane;

static void check(cudaError_t err) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(err));
        std::exit(1);
    }
}

template<typename T>
static T* buffer(uint64_t count) {
    T* ptr = nullptr;
    check(cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T)));
    return ptr;
}

__device__ static u64 mix(u64 value) {
    value += 0x9e3779b97f4a7c15ull;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ull;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebull;
    return value ^ (value >> 31);
}

__global__ void seed_input(uint32_t* bits, uint64_t words, F128* images, uint64_t rows,
                           unsigned pattern) {
    for (uint64_t j = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         j < words; j += uint64_t(gridDim.x) * blockDim.x) {
        bits[j] = pattern == 0 ? uint32_t(mix(j)) : pattern == 1 ? 0
                               : pattern == 2 ? 0xffffffffu : 0x55555555u;
        if (j < rows) images[j] = {mix(2 * j) | 1ull, mix(2 * j + 1)};
    }
}

__global__ void zero_points(GkrState* prefix, unsigned columns) {
    prefix->point[columns - 1] = {};
    prefix->point[columns - 2] = {};
}

__global__ void handoff_challenge(const GkrState* state, F128* next) {
    ShakeLane shake(state->shake);
    shake.absorb({1, 0}, {2, 0});
    const auto challenge = shake.sample();
    if (!threadIdx.x) *next = challenge;
}

static unsigned number(const char* text) {
    unsigned value = 0;
    const auto end = text + std::strlen(text);
    const auto result = std::from_chars(text, end, value);
    if (result.ec != std::errc{} || result.ptr != end) {
        std::fprintf(stderr, "Expected an unsigned integer: %s\n", text);
        std::exit(2);
    }
    return value;
}

static int bandwidth() {
    constexpr size_t bytes = size_t(1) << 30;
    auto* input = buffer<uint32_t>(bytes / sizeof(uint32_t));
    auto* output = buffer<uint32_t>(bytes / sizeof(uint32_t));
    cudaStream_t stream;
    cudaEvent_t begin, end;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    check(cudaMemsetAsync(input, 0xa5, bytes, stream));
    check(cudaMemcpyAsync(output, input, bytes, cudaMemcpyDeviceToDevice, stream));
    check(cudaStreamSynchronize(stream));
    for (unsigned i = 0; i < 5; ++i) {
        check(cudaEventRecord(begin, stream));
        check(cudaMemcpyAsync(output, input, bytes, cudaMemcpyDeviceToDevice, stream));
        check(cudaEventRecord(end, stream));
        check(cudaEventSynchronize(end));
        float ms;
        check(cudaEventElapsedTime(&ms, begin, end));
        std::printf("hbm_copy_sample=%u wall_ms=%.6f read_write_gb_s=%.6f\n",
                    i + 1, double(ms), 2.0 * bytes / (1e6 * ms));
    }
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(end));
    check(cudaStreamDestroy(stream));
    check(cudaFree(input));
    check(cudaFree(output));
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--bandwidth") == 0) return bandwidth();
    if (argc < 3 || argc == 7 || argc > 8) {
        std::fprintf(stderr, "Usage: %s ROW_LOG COLUMN_LOG [REPLAYS] [TAIL_PAIRS] [LOOKAHEAD_PAIRS] [FIXTURE PROOF]\n", argv[0]);
        return 2;
    }
    const unsigned t = number(argv[1]), s = number(argv[2]);
    const unsigned replays = argc >= 4 ? number(argv[3]) : 20;
    const unsigned tail = argc >= 5 ? number(argv[4]) : 1024;
    const unsigned lookahead = argc >= 6 ? number(argv[5]) : 0;
    if (t < 7 || s < 7 || t > 28 || s > 28 || t + s < 20 || t + s > 35 || !replays || !tail) {
        std::fprintf(stderr, "Invalid World BitZ shape or benchmark parameters\n");
        return 2;
    }
    const uint64_t rows = uint64_t(1) << t, columns = uint64_t(1) << s;
    size_t free_before, free_resident, capacity;
    check(cudaMemGetInfo(&free_before, &capacity));
    auto* bits = buffer<uint32_t>(rows * columns / 32);
    auto* images = buffer<F128>(rows);
    auto* prefix = buffer<GkrState>(1);
    auto* state = buffer<GkrState>(1);
    auto* proof = buffer<F128>(bitz_cuda::message_count(t, s));
    auto* row_weights = buffer<F128>(rows);
    auto* column_weights = buffer<F128>(columns);
    auto* target = buffer<F128>(1);

    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const bool export_proof = argc == 8;
    const bool fixture = export_proof && std::strcmp(argv[6], "-") != 0;
    const bool zero_point = fixture && std::getenv("BITZ_ZERO_POINT");
    const bool prepack = std::getenv("BITZ_PREPACK");
    const bool check_api = std::getenv("BITZ_CHECK_API");
    const bool profile = std::getenv("BITZ_PROFILE");
    auto variant = bitz_cuda::GkrVariant::automatic;
    if (const char* value = std::getenv("BITZ_GKR_VARIANT")) {
        if (std::strcmp(value, "baseline") == 0)
            variant = bitz_cuda::GkrVariant::baseline;
        else if (std::strcmp(value, "paired-short-columns") == 0)
            variant = bitz_cuda::GkrVariant::paired_short_columns;
        else if (std::strcmp(value, "delayed-leaf") == 0)
            variant = bitz_cuda::GkrVariant::delayed_leaf;
        else {
            std::fprintf(stderr, "Unknown BITZ_GKR_VARIANT: %s\n", value);
            return 2;
        }
    }
    auto* timing = profile || std::getenv("BITZ_TIMING") ? buffer<bitz_cuda::GkrTiming>(1) : nullptr;
    using Clock = std::chrono::steady_clock;
    const auto elapsed = [](Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };

    uint32_t shape[] = {t, s, 0, uint32_t(zero_point)};
    std::vector<F128> fixture_images;
    std::vector<uint8_t> transcript;
    if (fixture) {
        std::ifstream input(argv[6], std::ios::binary);
        if (!input.read(reinterpret_cast<char*>(shape), 3 * sizeof(uint32_t)) ||
            shape[0] != t || shape[1] != s || shape[2] > 3) {
            std::fprintf(stderr, "Invalid fixture shape or pattern: %s\n", argv[6]);
            return 1;
        }
        fixture_images.resize(rows);
        if (!input.read(reinterpret_cast<char*>(fixture_images.data()), rows * sizeof(F128))) {
            std::fprintf(stderr, "Short fixture row images: %s\n", argv[6]);
            return 1;
        }
        transcript.assign(std::istreambuf_iterator<char>(input), {});
        if (transcript.empty() || input.bad()) {
            std::fprintf(stderr, "Missing fixture transcript: %s\n", argv[6]);
            return 1;
        }
    } else {
        transcript.resize(32);
        transcript[0] = 1;
        transcript[16] = 2;
    }

    auto* encoded = buffer<uint8_t>(transcript.size());
    check(cudaMemcpyAsync(encoded, transcript.data(), transcript.size(), cudaMemcpyHostToDevice, stream));
    seed_input<<<4096, 256, 0, stream>>>(bits, rows * columns / 32, images, rows, shape[2]);
    if (fixture) check(cudaMemcpyAsync(images, fixture_images.data(), rows * sizeof(F128),
                                     cudaMemcpyHostToDevice, stream));
    check(bitz_cuda::prepare_prefix(prefix, encoded, transcript.size(), s, stream));
    if (zero_point) zero_points<<<1, 1, 0, stream>>>(prefix, s);
    check(cudaStreamSynchronize(stream));
    check(cudaFree(encoded));

    uint32_t* packed = nullptr;
    double prepack_ms = 0;
    if (prepack) {
        packed = buffer<uint32_t>(rows * columns / 32);
        const auto start = Clock::now();
        check(bitz_cuda::pack(t, s, bits, packed, stream));
        check(cudaStreamSynchronize(stream));
        prepack_ms = elapsed(start);
    }

    const bitz_cuda::Inputs in{bits, images, prefix, packed};
    bitz_cuda::Outputs out{state, proof, row_weights, column_weights, target, timing};
    GkrPlan* plan = nullptr;
    if (check_api) {
        auto invalid = out;
        invalid.row_weights = column_weights;
        if (bitz_cuda::make_plan(&plan, t, s, in, invalid, tail, lookahead) != cudaErrorInvalidValue)
            return 1;
        auto alias_input = in;
        alias_input.row_images = row_weights;
        if (bitz_cuda::make_plan(&plan, t, s, alias_input, out, tail, lookahead) != cudaErrorInvalidValue)
            return 1;
        invalid = out;
        invalid.row_weights = row_weights + 1;
        invalid.target = row_weights + rows - 1;
        if (bitz_cuda::make_plan(&plan, t, s, in, invalid, tail, lookahead) != cudaErrorInvalidValue)
            return 1;
    }
    const auto plan_start = Clock::now();
    check(bitz_cuda::make_plan(&plan, t, s, in, out, tail, lookahead, variant));
    const double plan_ms = elapsed(plan_start);
    double rebind_ms = 0;
    if (check_api) {
        check(bitz_cuda::launch(plan, stream));
        check(cudaStreamSynchronize(stream));
        F128 previous;
        check(cudaMemcpy(&previous, target, sizeof(previous), cudaMemcpyDeviceToHost));
        out.target = buffer<F128>(1);
        const auto start = Clock::now();
        check(bitz_cuda::rebind(plan, in, out));
        rebind_ms = elapsed(start);
        check(cudaFree(target));
        target = out.target;
        check(bitz_cuda::launch(plan, stream));
        check(cudaStreamSynchronize(stream));
        F128 updated;
        check(cudaMemcpy(&updated, target, sizeof(updated), cudaMemcpyDeviceToHost));
        if (previous.lo != updated.lo || previous.hi != updated.hi) {
            std::fprintf(stderr, "Rebound graph changed target\n");
            return 1;
        }
    }
    const unsigned lookahead_steps = bitz_cuda::lookahead_steps(plan);
    check(cudaMemGetInfo(&free_resident, &capacity));
    if (std::getenv("BITZ_REQUIRE_LOOKAHEAD") && !lookahead_steps) {
        std::fprintf(stderr, "No lookahead tiles scheduled for this shape and GPU\n");
        return 1;
    }
    const auto first_start = Clock::now();
    check(bitz_cuda::launch(plan, stream));
    check(cudaStreamSynchronize(stream));
    const double first_ms = elapsed(first_start);
    const char* warmup_setting = std::getenv("BITZ_WARMUPS");
    const unsigned warmups = warmup_setting ? number(warmup_setting) : 2;
    for (unsigned i = 0; i < warmups; ++i) check(bitz_cuda::launch(plan, stream));
    check(cudaStreamSynchronize(stream));
    cudaEvent_t begin, end;
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    double device_total = 0;
    for (unsigned i = 0; i < replays; ++i) {
        check(cudaEventRecord(begin, stream));
        const auto start = Clock::now();
        check(bitz_cuda::launch(plan, stream));
        check(cudaEventRecord(end, stream));
        check(cudaEventSynchronize(end));
        const auto wall = elapsed(start);
        float device;
        check(cudaEventElapsedTime(&device, begin, end));
        device_total += device;
        std::printf("gpu_sample=%u wall_ms=%.6f device_ms=%.6f\n", i + 1, wall, double(device));
    }
    if (!std::getenv("BITZ_SKIP_BATCH")) {
        check(cudaEventRecord(begin, stream));
        const auto batch_start = Clock::now();
        for (unsigned i = 0; i < replays; ++i) check(bitz_cuda::launch(plan, stream));
        check(cudaEventRecord(end, stream));
        check(cudaEventSynchronize(end));
        const auto batch_wall = elapsed(batch_start);
        float batch_device;
        check(cudaEventElapsedTime(&batch_device, begin, end));
        std::printf("gpu_batch=%u batch_wall_ms=%.6f batch_device_ms=%.6f\n",
                    replays, batch_wall / replays, double(batch_device) / replays);
    }

    if (profile) {
        check(cudaProfilerStart());
        check(bitz_cuda::launch(plan, stream));
        check(cudaStreamSynchronize(stream));
        check(cudaProfilerStop());
    }
    if (timing) {
        bitz_cuda::GkrTiming sample;
        check(cudaMemcpy(&sample, timing, sizeof(sample), cudaMemcpyDeviceToHost));
        std::printf("gpu_diagnostics=1 shake_ms=%.6f finish_reduce_ms=%.6f tail_arithmetic_ms=%.6f\n",
                    sample.shake_ns / 1e6, sample.finish_reduce_ns / 1e6, sample.tail_arithmetic_ns / 1e6);
    }
    F128 result;
    check(cudaMemcpy(&result, target, sizeof(result), cudaMemcpyDeviceToHost));
    std::printf("row_log=%u column_log=%u tail_pairs=%u lookahead_pairs=%u lookahead_steps=%u "
                "mean_ms=%.6f first_ms=%.6f plan_ms=%.6f prepack_ms=%.6f rebind_ms=%.6f "
                "resident_mib=%.3f target=%016llx%016llx\n",
                t, s, tail, lookahead, lookahead_steps, device_total / replays, first_ms, plan_ms, prepack_ms, rebind_ms,
                free_before > free_resident ? double(free_before - free_resident) / (1 << 20) : 0.0,
                result.hi, result.lo);

    if (export_proof) {
        auto* challenge = buffer<F128>(1);
        handoff_challenge<<<1, 32, 0, stream>>>(state, challenge);
        check(cudaStreamSynchronize(stream));
        std::ofstream file(argv[7], std::ios::binary);
        file.write(reinterpret_cast<const char*>(shape), sizeof(shape));
        const auto write = [&](const F128* device, uint64_t count) {
            std::vector<F128> data(count);
            check(cudaMemcpy(data.data(), device, count * sizeof(F128), cudaMemcpyDeviceToHost));
            file.write(reinterpret_cast<const char*>(data.data()), count * sizeof(F128));
        };
        write(proof, bitz_cuda::message_count(t, s));
        write(target, 1);
        write(challenge, 1);
        const auto point_address = [](const GkrState* source) {
            return reinterpret_cast<const F128*>(
                reinterpret_cast<const char*>(source) + offsetof(GkrState, point));
        };
        write(point_address(prefix), s);
        write(point_address(state), t + s);
        write(row_weights, rows);
        write(column_weights, columns);
        file.close();
        if (!file) {
            std::fprintf(stderr, "Cannot write GKR proof: %s\n", argv[7]);
            return 1;
        }
        check(cudaFree(challenge));
    }

    bitz_cuda::destroy(plan);
    if (packed) check(cudaFree(packed));
    check(cudaFree(bits));
    check(cudaFree(images));
    check(cudaFree(prefix));
    check(cudaFree(state));
    check(cudaFree(proof));
    check(cudaFree(row_weights));
    check(cudaFree(column_weights));
    check(cudaFree(target));
    if (timing) check(cudaFree(timing));
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(end));
    check(cudaStreamDestroy(stream));
}

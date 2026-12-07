#include "shake.cuh"

#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

__global__ void seed_input(uint32_t* bits, uint64_t words, F128* images, uint64_t rows) {
    for (uint64_t j = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         j < words; j += uint64_t(gridDim.x) * blockDim.x) {
        bits[j] = uint32_t(mix(j));
        if (j < rows) images[j] = {mix(2 * j) | 1ull, mix(2 * j + 1)};
    }
}

__global__ void seed_challenges(GkrState* prefix, unsigned columns, const F128* encoded) {
    ShakeLane shake(prefix->shake);
    if (encoded) {
        for (unsigned i = 0; i < 12; i += 2) shake.absorb(encoded[i], encoded[i + 1]);
    } else {
        shake.absorb({1, 0}, {2, 0});
    }
    for (unsigned i = 0; i < columns; ++i) {
        const auto r = shake.sample();
        if (threadIdx.x == 0) prefix->point[i] = r;
    }
    shake.save(prefix->shake);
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

int main(int argc, char** argv) {
    if (argc < 3 || argc == 7 || argc > 8) {
        std::fprintf(stderr, "Usage: %s ROW_LOG COLUMN_LOG [REPLAYS] [TAIL_PAIRS] [LOOKAHEAD_PAIRS] [PREFIX PROOF]\n", argv[0]);
        return 2;
    }
    const unsigned t = number(argv[1]), s = number(argv[2]);
    const unsigned replays = argc >= 4 ? number(argv[3]) : 20;
    const unsigned tail = argc >= 5 ? number(argv[4]) : 1024;
    const unsigned lookahead = argc >= 6 ? number(argv[5]) : 8192;
    if (t < 7 || s < 7 || t > 28 || s > 28 || t + s < 20 || t + s > 35 || !replays || !tail) {
        std::fprintf(stderr, "Invalid World BitZ shape or benchmark parameters\n");
        return 2;
    }
    const uint64_t rows = uint64_t(1) << t, columns = uint64_t(1) << s;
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
    check(cudaMemsetAsync(prefix, 0, sizeof(GkrState), stream));
    seed_input<<<4096, 256, 0, stream>>>(bits, rows * columns / 32, images, rows);
    F128* encoded = nullptr;
    if (argc == 8) {
        F128 raw[12];
        FILE* file = std::fopen(argv[6], "rb");
        if (!file || std::fread(raw, 1, sizeof(raw), file) != sizeof(raw) ||
            std::fgetc(file) != EOF || std::ferror(file) || std::fclose(file) != 0) {
            std::fprintf(stderr, "Cannot read 192-byte transcript prefix: %s\n", argv[6]);
            return 1;
        }
        encoded = buffer<F128>(12);
        check(cudaMemcpyAsync(encoded, raw, sizeof(raw), cudaMemcpyHostToDevice, stream));
        check(cudaStreamSynchronize(stream));
    }
    seed_challenges<<<1, 32, 0, stream>>>(prefix, s, encoded);
    check(cudaStreamSynchronize(stream));

    if (encoded) check(cudaFree(encoded));

    GkrPlan* plan = nullptr;
    check(bitz_cuda::make_plan(&plan, t, s, {bits, images, prefix},
                               {state, proof, row_weights, column_weights, target}, tail, lookahead));
    for (unsigned i = 0; i < 4; ++i) check(bitz_cuda::launch(plan, stream));
    check(cudaStreamSynchronize(stream));
    cudaEvent_t begin, end;
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    check(cudaEventRecord(begin, stream));
    for (unsigned i = 0; i < replays; ++i) check(bitz_cuda::launch(plan, stream));
    check(cudaEventRecord(end, stream));
    check(cudaEventSynchronize(end));
    float ms;
    check(cudaEventElapsedTime(&ms, begin, end));
    F128 result;
    check(cudaMemcpy(&result, target, sizeof(result), cudaMemcpyDeviceToHost));
    std::printf("row_log=%u column_log=%u tail_pairs=%u lookahead_pairs=%u mean_ms=%.3f target=%016llx%016llx\n",
                t, s, tail, lookahead, double(ms) / replays, result.hi, result.lo);

    if (argc == 8) {
        std::vector<F128> messages(bitz_cuda::message_count(t, s));
        check(cudaMemcpy(messages.data(), proof, messages.size() * sizeof(F128),
                         cudaMemcpyDeviceToHost));
        const uint32_t shape[] = {t, s};
        FILE* file = std::fopen(argv[7], "wb");
        if (!file || std::fwrite(shape, sizeof(uint32_t), 2, file) != 2 ||
            std::fwrite(messages.data(), sizeof(F128), messages.size(), file) != messages.size() ||
            std::fwrite(&result, sizeof(F128), 1, file) != 1 || std::fclose(file) != 0) {
            std::fprintf(stderr, "Cannot write GKR proof: %s\n", argv[7]);
            return 1;
        }
    }

    bitz_cuda::destroy(plan);
    check(cudaFree(bits));
    check(cudaFree(images));
    check(cudaFree(prefix));
    check(cudaFree(state));
    check(cudaFree(proof));
    check(cudaFree(row_weights));
    check(cudaFree(column_weights));
    check(cudaFree(target));
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(end));
    check(cudaStreamDestroy(stream));
}

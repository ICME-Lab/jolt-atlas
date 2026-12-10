#include "shake.cuh"
#include "ligerito.cuh"
#include <cuda_profiler_api.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using bitz_cuda::GkrPlan;
using bitz_cuda::Integer128;
using bitz_cuda::PostState;
using bitz_cuda::RingState;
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
                               : pattern == 3 ? 0x55555555u : 0xffffffffu;
        if (j < rows) images[j] = {mix(2 * j) | 1ull, mix(2 * j + 1)};
    }
}

__global__ void fixture_row_exponents(Integer128* rows, uint64_t count, unsigned pattern) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) rows[i] = {mix(i), pattern == 4 ? (1ull << 35) : 0};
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

__global__ void continuation_challenge(const bitz_cuda::ShakeState* state, F128* next) {
    ShakeLane shake(*state);
    shake.absorb({1, 0}, {2, 0});
    const auto challenge = shake.sample();
    if (!threadIdx.x) *next = challenge;
}

template<class T>
static void write_device(std::ofstream& out, const T* data, size_t count) {
    if (!count) return;
    std::vector<T> host(count);
    check(cudaMemcpy(host.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost));
    out.write(reinterpret_cast<const char*>(host.data()), count * sizeof(T));
}

static bool export_ligerito(const bitz_cuda::LigeritoPlan* plan, unsigned levels,
                            const std::string& path, cudaStream_t stream) {
    const auto proof = bitz_cuda::ligerito_records(plan);
    auto* continuation = buffer<F128>(1);
    continuation_challenge<<<1, 32, 0, stream>>>(proof.shake, continuation);
    check(cudaStreamSynchronize(stream));
    std::ofstream out(path, std::ios::binary);
    const uint32_t header[] = {levels, proof.sumcheck_count, proof.ood_count, proof.fold_count};
    out.write("LGO1", 4);
    out.write(reinterpret_cast<const char*>(header), sizeof(header));
    write_device(out, proof.roots, size_t(levels) * 32);
    write_device(out, proof.sumcheck, size_t(proof.sumcheck_count) * 2);
    write_device(out, proof.ood, proof.ood_count);
    write_device(out, proof.residual, 32);
    write_device(out, proof.fold_nonces, proof.fold_count);
    write_device(out, proof.query_nonces, levels);
    write_device(out, continuation, 1);
    check(cudaFree(continuation));
    for (unsigned i = 0; i < levels; ++i) {
        const auto opening = bitz_cuda::ligerito_opening(plan, i);
        uint32_t geometry[] = {opening.row_count, opening.row_width, 0};
        check(cudaMemcpy(&geometry[2], opening.path_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        out.write(reinterpret_cast<const char*>(geometry), sizeof(geometry));
        write_device(out, opening.rows, size_t(geometry[0]) * geometry[1]);
        write_device(out, opening.path, size_t(geometry[2]) * 32);
    }
    out.close();
    return bool(out);
}

static bool is_bitz_128_statement(const std::vector<uint8_t>& statement, size_t suffix_bytes) {
    constexpr char tag[] = "bitz/pcs/security/v1";
    constexpr uint8_t profile[] = {128, 0, 0, 0};
    constexpr size_t pcs_bytes = sizeof(tag) - 1 + sizeof(uint64_t) + sizeof(profile);
    if (statement.size() < suffix_bytes + pcs_bytes) return false;
    const auto* pcs = statement.data() + statement.size() - suffix_bytes - pcs_bytes;
    return std::memcmp(pcs, tag, sizeof(tag) - 1) == 0 &&
           std::memcmp(pcs + pcs_bytes - sizeof(profile), profile, sizeof(profile)) == 0;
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

static int benchmark_commitment(int argc, char** argv) {
    if (argc != 8 && argc != 9) {
        std::fprintf(stderr, "Usage: %s --commit ROW_LOG COLUMN_LOG PROFILE PATTERN REPLAYS DOMAIN [EXPORT]\n", argv[0]);
        return 2;
    }
    const unsigned t = number(argv[2]), s = number(argv[3]), profile = number(argv[4]);
    const unsigned pattern = number(argv[5]), replays = number(argv[6]);
    if (t < 7 || t > 28 || s < 7 || s > 28 || t + s < 20 || t + s > 35 ||
        (profile != 100 && profile != 128) || pattern > 4 || !replays) {
        std::fprintf(stderr, "Invalid World BitZ commitment settings\n");
        return 2;
    }
    std::ifstream domain(argv[7], std::ios::binary);
    const std::vector<uint8_t> bytes{std::istreambuf_iterator<char>(domain), {}};
    if (bytes.empty() || domain.bad()) {
        std::fprintf(stderr, "Missing commitment transcript domain\n");
        return 2;
    }
    const unsigned log_words = t + s - 7;
    const uint64_t words = uint64_t{4} << log_words;
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    size_t before, ready, resident, capacity;
    check(cudaMemGetInfo(&before, &capacity));
    auto* bits = buffer<uint32_t>(words);
    seed_input<<<4096, 256, 0, stream>>>(bits, words, nullptr, 0, pattern);
    auto* encoded = buffer<uint8_t>(bytes.size());
    auto* seed = buffer<bitz_cuda::ShakeState>(1);
    check(cudaMemcpyAsync(encoded, bytes.data(), bytes.size(), cudaMemcpyHostToDevice, stream));
    check(bitz_cuda::prepare_transcript(seed, encoded, bytes.size(), stream));
    check(cudaStreamSynchronize(stream));
    check(cudaFree(encoded));
    check(cudaMemGetInfo(&ready, &capacity));

    using Clock = std::chrono::steady_clock;
    const auto elapsed = [](Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    bitz_cuda::CommitmentPlan* plan = nullptr;
    const auto start = Clock::now();
    check(bitz_cuda::make_commitment_plan(&plan, bits, log_words, profile, seed, stream));
    const auto setup_ms = elapsed(start);
    check(cudaMemGetInfo(&resident, &capacity));
    std::printf("commit_profile=%u row_log=%u column_log=%u commit_setup_ms=%.6f "
                "input_bytes=%zu plan_bytes=%zu resident_bytes=%zu\n",
                profile, t, s, setup_ms, before - ready, ready - resident, before - resident);
    cudaEvent_t begin, end;
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    const auto timed = [&](const char* phase, unsigned sample) {
        const auto wall_start = Clock::now();
        check(cudaEventRecord(begin, stream));
        check(bitz_cuda::launch_commitment(plan, stream));
        check(cudaEventRecord(end, stream));
        check(cudaEventSynchronize(end));
        float device_ms;
        check(cudaEventElapsedTime(&device_ms, begin, end));
        std::printf("commit_%s=%u device_ms=%.6f wall_ms=%.6f\n",
                    phase, sample, double(device_ms), elapsed(wall_start));
    };
    timed("first", 0);
    for (unsigned i = 0; i < replays; ++i) timed("sample", i + 1);

    bool ok = true;
    if (argc == 9) {
        const auto view = bitz_cuda::commitment_view(plan);
        auto* continuation = buffer<F128>(1);
        continuation_challenge<<<1, 32, 0, stream>>>(view.transcript, continuation);
        check(cudaStreamSynchronize(stream));
        std::ofstream proof(argv[8], std::ios::binary);
        write_device(proof, view.root, 32);
        if (profile == 100) {
            write_device(proof, view.ood_point, log_words);
            write_device(proof, view.ood_value, 1);
        }
        write_device(proof, continuation, 1);
        proof.close();
        ok = bool(proof);
        check(cudaFree(continuation));
    }
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(end));
    bitz_cuda::destroy_commitment(plan);
    check(cudaFree(seed));
    check(cudaFree(bits));
    check(cudaStreamDestroy(stream));
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--commit") == 0)
        return benchmark_commitment(argc, argv);
    if (argc < 3 || argc > 7) {
        std::fprintf(stderr, "Usage: %s ROW_LOG COLUMN_LOG [REPLAYS] [TAIL_PAIRS] [FIXTURE [PROOF]]\n", argv[0]);
        return 2;
    }
    const unsigned t = number(argv[1]), s = number(argv[2]);
    const unsigned replays = argc >= 4 ? number(argv[3]) : 20;
    const unsigned tail = argc >= 5 ? number(argv[4]) : 1024;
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
    const bool export_proof = argc == 7;
    const bool fixture = argc >= 6 && std::strcmp(argv[5], "-") != 0;
    const bool opening_columns = std::getenv("BITZ_OPENING_COLUMNS");
    const bool zero_point = fixture && std::getenv("BITZ_ZERO_POINT");
    if (opening_columns && (!fixture || zero_point)) {
        std::fprintf(stderr, "BITZ_OPENING_COLUMNS requires an opening fixture and ordinary challenges\n");
        return 2;
    }
    const auto* post_statement_file = std::getenv("BITZ_POST_STATEMENT");
    const auto* ring_statement_file = std::getenv("BITZ_RING_STATEMENT");
    const auto* ligerito_file = std::getenv("BITZ_LIGERITO_INPUT");
    if (ring_statement_file && !post_statement_file) {
        std::fprintf(stderr, "BITZ_RING_STATEMENT requires BITZ_POST_STATEMENT\n");
        return 2;
    }
    const bool prepack = std::getenv("BITZ_PREPACK");
    if ((opening_columns || post_statement_file) && prepack) {
        std::fprintf(stderr, "The integrated graph packs the original witness on replay\n");
        return 2;
    }
    const bool check_api = std::getenv("BITZ_CHECK_API");
    const bool profile = std::getenv("BITZ_PROFILE");
    auto* timing = profile || std::getenv("BITZ_TIMING") ? buffer<bitz_cuda::GkrTiming>(1) : nullptr;
    using Clock = std::chrono::steady_clock;
    const auto elapsed = [](Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };

    uint32_t shape[] = {t, s, 0, uint32_t(zero_point)};
    std::vector<F128> fixture_images, fixture_powers;
    std::vector<Integer128> fixture_exponents;
    bool compact_columns = false;
    std::vector<uint8_t> transcript;
    if (fixture) {
        std::ifstream input(argv[5], std::ios::binary);
        if (!input.read(reinterpret_cast<char*>(shape), 3 * sizeof(uint32_t)) ||
            shape[0] != t || shape[1] != s || shape[2] > 4) {
            std::fprintf(stderr, "Invalid fixture shape or pattern: %s\n", argv[5]);
            return 1;
        }
        if (opening_columns) {
            uint32_t format;
            fixture_powers.resize(16 * 256);
            if (!input.read(reinterpret_cast<char*>(&format), sizeof(format)) ||
                (format != 0x324C4F43u && format != 0x32534C43u) ||
                !input.read(reinterpret_cast<char*>(fixture_powers.data()), fixture_powers.size() * sizeof(F128))) {
                std::fprintf(stderr, "Invalid column opening fixture (regenerate for bitz/v2): %s\n", argv[5]);
                return 1;
            }
            compact_columns = format == 0x32534C43u;
            if (!compact_columns) {
                fixture_exponents.resize(rows);
                if (!input.read(reinterpret_cast<char*>(fixture_exponents.data()), rows * sizeof(Integer128))) {
                    std::fprintf(stderr, "Short fixture row exponents: %s\n", argv[5]);
                    return 1;
                }
            }
        } else {
            fixture_images.resize(rows);
            if (!input.read(reinterpret_cast<char*>(fixture_images.data()), rows * sizeof(F128))) {
                std::fprintf(stderr, "Short fixture row images: %s\n", argv[5]);
                return 1;
            }
        }
        transcript.assign(std::istreambuf_iterator<char>(input), {});
        if (transcript.empty() || input.bad()) {
            std::fprintf(stderr, "Missing fixture transcript: %s\n", argv[5]);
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
    Integer128* row_exponents = nullptr;
    Integer128* column_sums = nullptr;
    F128* powers = nullptr;
    bitz_cuda::ShakeState* opening_transcript = nullptr;
    if (opening_columns) {
        row_exponents = buffer<Integer128>(rows);
        column_sums = buffer<Integer128>(columns);
        powers = buffer<F128>(fixture_powers.size());
        opening_transcript = buffer<bitz_cuda::ShakeState>(1);
        if (compact_columns) {
            fixture_row_exponents<<<unsigned((rows + 255) / 256), 256, 0, stream>>>(
                row_exponents, rows, shape[2]);
        } else {
            check(cudaMemcpyAsync(row_exponents, fixture_exponents.data(), rows * sizeof(Integer128),
                                  cudaMemcpyHostToDevice, stream));
        }
        check(cudaMemcpyAsync(powers, fixture_powers.data(), fixture_powers.size() * sizeof(F128),
                              cudaMemcpyHostToDevice, stream));
        check(bitz_cuda::prepare_transcript(opening_transcript, encoded, transcript.size(), stream));
    } else {
        if (fixture) check(cudaMemcpyAsync(images, fixture_images.data(), rows * sizeof(F128),
                                          cudaMemcpyHostToDevice, stream));
        check(bitz_cuda::prepare_prefix(prefix, encoded, transcript.size(), s, stream));
    }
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

    bitz_cuda::Inputs in{bits, images, prefix, packed};
    if (opening_columns) {
        in.row_images = nullptr;
        in.prefix = nullptr;
        in.columns = {row_exponents, powers, opening_transcript, column_sums, images, prefix};
    }
    bitz_cuda::Outputs out{state, proof, row_weights, column_weights, target, timing};
    if (post_statement_file) {
        std::ifstream file(post_statement_file, std::ios::binary);
        const std::vector<uint8_t> statement{
            std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
        if (statement.empty() || file.bad()) {
            std::fprintf(stderr, "Missing post-GKR statement: %s\n", post_statement_file);
            return 1;
        }
        if (ligerito_file && !is_bitz_128_statement(statement, 2 * sizeof(uint64_t))) {
            std::fprintf(stderr, "Ligerito requires a 128-bit post-GKR fixture: %s\n", post_statement_file);
            return 1;
        }
        auto* device_statement = buffer<uint8_t>(statement.size());
        out.post = {device_statement, statement.size(),
                    buffer<PostState>(1), buffer<F128>(2*(t+s)+1),
                    timing ? buffer<bitz_cuda::PostTiming>(1) : nullptr};
        check(cudaMemcpyAsync(device_statement, statement.data(), statement.size(),
                              cudaMemcpyHostToDevice, stream));
        check(cudaStreamSynchronize(stream));
    }
    if (ring_statement_file) {
        std::ifstream file(ring_statement_file, std::ios::binary);
        uint32_t header[3]{};
        if (!file.read(reinterpret_cast<char*>(header),sizeof(header)) ||
            header[0]!=0x31474e52u || !header[1] || header[1]>4096 ||
            (header[2] && header[2]!=t+s-7)) {
            std::fprintf(stderr,"Invalid ring switch fixture: %s\n",ring_statement_file);
            return 1;
        }
        std::vector<uint8_t> statement(header[1]);
        std::vector<F128> ood(header[2] ? header[2]+1 : 0);
        if (!file.read(reinterpret_cast<char*>(statement.data()),statement.size()) ||
            (!ood.empty() && !file.read(reinterpret_cast<char*>(ood.data()),ood.size()*sizeof(F128))) ||
            file.peek()!=std::char_traits<char>::eof()) {
            std::fprintf(stderr,"Malformed ring switch fixture: %s\n",ring_statement_file);
            return 1;
        }
        if (ligerito_file && (!ood.empty() || !is_bitz_128_statement(statement, sizeof(uint64_t)))) {
            std::fprintf(stderr, "Ligerito requires a 128-bit ring fixture: %s\n", ring_statement_file);
            return 1;
        }
        auto* binding=buffer<uint8_t>(statement.size());
        check(cudaMemcpyAsync(binding,statement.data(),statement.size(),cudaMemcpyHostToDevice,stream));
        F128* point=nullptr;
        if (!ood.empty()) {
            point=buffer<F128>(ood.size());
            check(cudaMemcpyAsync(point,ood.data(),ood.size()*sizeof(F128),cudaMemcpyHostToDevice,stream));
        }
        out.ring={binding,statement.size(),point,point ? point+header[2] : nullptr,
                  buffer<RingState>(1),buffer<F128>(128)};
        check(cudaStreamSynchronize(stream));
    }
    GkrPlan* plan = nullptr;
    if (check_api) {
        auto invalid = out;
        invalid.row_weights = column_weights;
        if (bitz_cuda::make_plan(&plan, t, s, in, invalid, tail) != cudaErrorInvalidValue)
            return 1;
        auto alias_input = in;
        if (opening_columns) alias_input.columns.row_images = row_weights;
        else alias_input.row_images = row_weights;
        if (bitz_cuda::make_plan(&plan, t, s, alias_input, out, tail) != cudaErrorInvalidValue)
            return 1;
        invalid = out;
        invalid.row_weights = row_weights + 1;
        invalid.target = row_weights + rows - 1;
        if (bitz_cuda::make_plan(&plan, t, s, in, invalid, tail) != cudaErrorInvalidValue)
            return 1;
    }
    const auto plan_start = Clock::now();
    check(bitz_cuda::make_plan(&plan, t, s, in, out, tail));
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
    bitz_cuda::LigeritoPlan* back = nullptr;
    uint32_t back_levels = 0;
    F128* initial_codeword = nullptr;
    uint8_t* initial_tree = nullptr;
    if (const char* path = ligerito_file) {
        if (!out.ring.state) {
            std::fprintf(stderr, "BITZ_LIGERITO_INPUT requires the 128-bit ring fixture\n");
            return 1;
        }
        std::ifstream file(path, std::ios::binary);
        char magic[4]{};
        uint32_t geometry[2];
        file.read(magic, sizeof(magic));
        const bool generate = std::memcmp(magic, "LGC2", 4) == 0;
        if ((!generate && std::memcmp(magic, "LGI2", 4) != 0) ||
            !file.read(reinterpret_cast<char*>(geometry), sizeof(geometry)) ||
            geometry[0] != t + s - 7 || geometry[1] < 2 || geometry[1] > 8) {
            std::fprintf(stderr, "Invalid Ligerito commitment fixture: %s\n", path);
            return 1;
        }
        back_levels = geometry[1];
        bitz_cuda::LigeritoLevel levels[8]{};
        static_assert(sizeof(bitz_cuda::LigeritoLevel) == 9 * sizeof(uint32_t));
        if (!file.read(reinterpret_cast<char*>(levels), back_levels * sizeof(levels[0])) ||
            levels[0].folds != 4 || levels[0].log_inverse_rate != 1) {
            std::fprintf(stderr, "Invalid Ligerito parameters: %s\n", path);
            return 1;
        }
        for (unsigned i = 0; i < back_levels; ++i) {
            if (levels[i].query_grind || levels[i].ood) {
                std::fprintf(stderr, "Expected unique decoding with fold-only PoW: %s\n", path);
                return 1;
            }
        }
        const size_t leaves = size_t{1} << (geometry[0] - 3);
        const size_t codeword_words = leaves * 16;
        const size_t tree_bytes = (2 * leaves - 1) * 32;
        initial_codeword = buffer<F128>(codeword_words);
        initial_tree = buffer<uint8_t>(tree_bytes);
        if (generate) {
            if (file.peek() != std::char_traits<char>::eof()) {
                std::fprintf(stderr, "Unexpected Ligerito configuration data: %s\n", path);
                return 1;
            }
            const auto start = Clock::now();
            check(bitz_cuda::prepare_ligerito_commitment(bits, geometry[0], levels[0],
                                                         initial_codeword, initial_tree, stream));
            std::printf("initial_commitment_ms=%.6f\n", elapsed(start));
        } else {
            // Stream the reusable commitment to VRAM without retaining a host copy.
            std::vector<char> chunk(1 << 20);
            auto upload = [&](void* dest, size_t bytes) {
                auto* output = static_cast<char*>(dest);
                for (size_t done = 0; done < bytes;) {
                    const size_t count = std::min(bytes - done, chunk.size());
                    if (!file.read(chunk.data(), count)) return false;
                    check(cudaMemcpy(output + done, chunk.data(), count, cudaMemcpyHostToDevice));
                    done += count;
                }
                return true;
            };
            if (!upload(initial_codeword, codeword_words * sizeof(F128)) ||
                !upload(initial_tree, tree_bytes) || file.peek() != std::char_traits<char>::eof()) {
                std::fprintf(stderr, "Invalid Ligerito commitment data: %s\n", path);
                return 1;
            }
        }
        check(bitz_cuda::make_ligerito_plan(&back, {geometry[0], bits, bitz_cuda::ring_basis(plan),
              out.ring.state, initial_codeword, initial_tree, bitz_cuda::opening_scratch(plan)},
              levels, back_levels));
    }
    const auto launch_opening = [&] {
        check(bitz_cuda::launch(plan, stream));
        if (back) check(bitz_cuda::launch_ligerito(back, stream));
    };
    check(cudaMemGetInfo(&free_resident, &capacity));
    const auto first_start = Clock::now();
    launch_opening();
    check(cudaStreamSynchronize(stream));
    const double first_ms = elapsed(first_start);
    const char* warmup_setting = std::getenv("BITZ_WARMUPS");
    const unsigned warmups = warmup_setting ? number(warmup_setting) : 2;
    for (unsigned i = 0; i < warmups; ++i) launch_opening();
    check(cudaStreamSynchronize(stream));
    cudaEvent_t begin, end, handoff{};
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    if (back) check(cudaEventCreate(&handoff));
    double device_total = 0;
    for (unsigned i = 0; i < replays; ++i) {
        check(cudaEventRecord(begin, stream));
        const auto start = Clock::now();
        check(bitz_cuda::launch(plan, stream));
        if (back) {
            check(cudaEventRecord(handoff, stream));
            check(bitz_cuda::launch_ligerito(back, stream));
        }
        check(cudaEventRecord(end, stream));
        check(cudaEventSynchronize(end));
        const auto wall = elapsed(start);
        float device;
        check(cudaEventElapsedTime(&device, begin, end));
        device_total += device;
        if (back) {
            float prefix_ms, ligerito_ms;
            check(cudaEventElapsedTime(&prefix_ms, begin, handoff));
            check(cudaEventElapsedTime(&ligerito_ms, handoff, end));
            std::printf("opening_sample=%u prefix_ms=%.6f ligerito_ms=%.6f\n",
                        i + 1, double(prefix_ms), double(ligerito_ms));
        }
        std::printf("gpu_sample=%u wall_ms=%.6f device_ms=%.6f\n", i + 1, wall, double(device));
    }
    if (!std::getenv("BITZ_SKIP_BATCH")) {
        check(cudaEventRecord(begin, stream));
        const auto batch_start = Clock::now();
        for (unsigned i = 0; i < replays; ++i) launch_opening();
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
        launch_opening();
        check(cudaStreamSynchronize(stream));
        check(cudaProfilerStop());
    }
    if (timing) {
        bitz_cuda::GkrTiming sample;
        check(cudaMemcpy(&sample, timing, sizeof(sample), cudaMemcpyDeviceToHost));
        std::printf("gpu_diagnostics=1 shake_ms=%.6f finish_reduce_ms=%.6f tail_arithmetic_ms=%.6f\n",
                    sample.shake_ns / 1e6, sample.finish_reduce_ns / 1e6, sample.tail_arithmetic_ns / 1e6);
        if (opening_columns) {
            const u64 wait = sample.column_hash_end_ns > sample.tree_ready_ns
                ? sample.column_hash_end_ns - sample.tree_ready_ns : 0;
            std::printf("column_timing=1 hash_ms=%.6f wait_ms=%.6f\n",
                        (sample.column_hash_end_ns - sample.column_hash_start_ns) / 1e6, wait / 1e6);
        }
    }
    F128 result;
    check(cudaMemcpy(&result, target, sizeof(result), cudaMemcpyDeviceToHost));
    std::printf("row_log=%u column_log=%u tail_pairs=%u "
                "mean_ms=%.6f first_ms=%.6f plan_ms=%.6f prepack_ms=%.6f rebind_ms=%.6f "
                "resident_mib=%.3f target=%016llx%016llx\n",
                t, s, tail, device_total / replays, first_ms, plan_ms, prepack_ms, rebind_ms,
                free_before > free_resident ? double(free_before - free_resident) / (1 << 20) : 0.0,
                result.hi, result.lo);

    PostState post{};
    if (out.post.state) {
        check(cudaMemcpy(&post, out.post.state, sizeof(post), cudaMemcpyDeviceToHost));
        if (!post.valid) {
            std::fprintf(stderr, "Post-GKR inner-product claim failed its device check\n");
            return 1;
        }
        std::printf("post_valid=1 post_evaluation=%016llx%016llx\n",
                    post.evaluation.hi, post.evaluation.lo);
    }
    if (out.post.timing) {
        bitz_cuda::PostTiming record;
        check(cudaMemcpy(&record, out.post.timing, sizeof(record), cudaMemcpyDeviceToHost));
        constexpr double ms = 1e6;
        std::printf("post_timing=1 digest_ready_ms=%.6f elapsed_ms=%.6f projection_ms=%.6f "
                    "row_rounds_ms=%.6f column_contraction_ms=%.6f column_rounds_ms=%.6f ring_ms=%.6f\n",
                    (record.digest_done_ns - record.start_ns) / ms,
                    (record.finish_ns - record.start_ns) / ms,
                    (record.projection_done_ns - record.start_ns) / ms,
                    (record.rows_done_ns - record.projection_done_ns) / ms,
                    (record.columns_ready_ns - record.rows_done_ns) / ms,
                    (record.finish_ns - record.columns_ready_ns) / ms,
                    out.ring.state ? (record.ring_done_ns - record.finish_ns) / ms : 0.0);
        u64 last = record.start_ns;
        for (unsigned round = 0; round < t+s; ++round) {
            const u64 done = record.round_done_ns[round];
            std::printf("post_round=%u elapsed_ms=%.6f interval_ms=%.6f\n",
                        round + 1, (done - record.start_ns) / ms, (done - last) / ms);
            last = done;
        }
    }

    RingState ring{};
    if (out.ring.state) {
        check(cudaMemcpy(&ring,out.ring.state,sizeof(ring),cudaMemcpyDeviceToHost));
        if (!ring.valid) {
            std::fprintf(stderr,"Ring switch claim failed its device check\n");
            return 1;
        }
        auto* device_valid = buffer<unsigned>(1);
        check(bitz_cuda::check_ring_basis(plan, device_valid, stream));
        unsigned valid = 0;
        check(cudaMemcpyAsync(&valid, device_valid, sizeof(valid), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        check(cudaFree(device_valid));
        if (!valid) {
            std::fprintf(stderr, "Packed witness and ring basis do not open to the ring target\n");
            return 1;
        }
        std::puts("ring_basis_valid=1");
        std::printf("ring_valid=1 packed_target=%016llx%016llx\n",ring.target.hi,ring.target.lo);
    }

    if (back) {
        unsigned valid;
        check(cudaMemcpy(&valid, bitz_cuda::ligerito_records(back).valid, sizeof(valid),
                         cudaMemcpyDeviceToHost));
        if (!valid) {
            std::fprintf(stderr, "Ligerito CUDA rejected the handoff or exhausted a nonce range\n");
            return 1;
        }
        const auto records = bitz_cuda::ligerito_records(back);
        uint64_t fold_attempts[28], query_attempts[8];
        check(cudaMemcpy(fold_attempts, records.fold_attempts,
                         records.fold_count * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(query_attempts, records.query_attempts,
                         back_levels * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        uint64_t fold_total = 0, query_total = 0;
        for (unsigned i = 0; i < records.fold_count; ++i) fold_total += fold_attempts[i];
        for (unsigned i = 0; i < back_levels; ++i) query_total += query_attempts[i];
        std::printf("ligerito_levels=%u fold_hashes=%llu query_hashes=%llu\n",
                    back_levels, static_cast<unsigned long long>(fold_total),
                    static_cast<unsigned long long>(query_total));
        if (export_proof && !export_ligerito(back, back_levels, std::string(argv[6]) + ".ligerito",
                                             stream)) return 1;
        bitz_cuda::destroy_ligerito(back);
        check(cudaFree(initial_codeword));
        check(cudaFree(initial_tree));
    }

    if (export_proof) {
        auto* challenge = buffer<F128>(1);
        handoff_challenge<<<1, 32, 0, stream>>>(state, challenge);
        check(cudaStreamSynchronize(stream));
        std::ofstream file(argv[6], std::ios::binary);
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
            std::fprintf(stderr, "Cannot write GKR proof: %s\n", argv[6]);
            return 1;
        }
        if (opening_columns) {
            const std::string sum_path = std::string(argv[6]) + ".columns";
            std::vector<Integer128> sums(columns);
            check(cudaMemcpy(sums.data(), column_sums, columns * sizeof(Integer128), cudaMemcpyDeviceToHost));
            std::ofstream sum_file(sum_path, std::ios::binary);
            sum_file.write(reinterpret_cast<const char*>(sums.data()), columns * sizeof(Integer128));
            sum_file.close();
            if (!sum_file) {
                std::fprintf(stderr, "Cannot write column sums: %s\n", sum_path.c_str());
                return 1;
            }
        }
        if (out.post.state) {
            const std::string post_path=std::string(argv[6])+".post";
            std::ofstream post_file(post_path,std::ios::binary);
            std::vector<F128> records(2*(t+s)+1);
            check(cudaMemcpy(records.data(),out.post.messages,records.size()*sizeof(F128),
                             cudaMemcpyDeviceToHost));
            const auto* post_shake=reinterpret_cast<const bitz_cuda::ShakeState*>(
                reinterpret_cast<const char*>(out.post.state)+offsetof(PostState,shake));
            continuation_challenge<<<1,32,0,stream>>>(post_shake,challenge);
            F128 next;
            check(cudaMemcpyAsync(&next,challenge,sizeof(F128),cudaMemcpyDeviceToHost,stream));
            check(cudaStreamSynchronize(stream));
            post_file.write(reinterpret_cast<const char*>(records.data()),records.size()*sizeof(F128));
            post_file.write(reinterpret_cast<const char*>(post.point),(t+s)*sizeof(F128));
            post_file.write(reinterpret_cast<const char*>(&next),sizeof(F128));
            post_file.close();
            if (!post_file) {
                std::fprintf(stderr, "Cannot write post-GKR proof: %s\n",post_path.c_str());
                return 1;
            }
        }
        if (out.ring.state) {
            const std::string path=std::string(argv[6])+".ring";
            std::ofstream ring_file(path,std::ios::binary);
            const auto write_host=[&](const F128* records,uint64_t count) {
                ring_file.write(reinterpret_cast<const char*>(records),count*sizeof(F128));
            };
            const auto* ring_shake=reinterpret_cast<const bitz_cuda::ShakeState*>(
                reinterpret_cast<const char*>(out.ring.state)+offsetof(RingState,shake));
            continuation_challenge<<<1,32,0,stream>>>(ring_shake,challenge);
            check(cudaStreamSynchronize(stream));
            F128 next,claims[128];
            check(cudaMemcpy(claims,out.ring.claims,sizeof(claims),cudaMemcpyDeviceToHost));
            check(cudaMemcpy(&next,challenge,sizeof(F128),cudaMemcpyDeviceToHost));
            write_host(claims,128);
            write_host(ring.batching_point,7);
            write_host(&ring.ood_coefficient,1);
            write_host(&ring.target,1);
            write_host(&next,1);
            if (!std::getenv("BITZ_SKIP_RING_BASIS_EXPORT")) {
                const auto* basis=bitz_cuda::ring_basis(plan);
                const uint64_t count=rows*columns/128;
                std::vector<F128> chunk(std::min<uint64_t>(count,1u<<16));
                for (uint64_t i=0;i<count;i+=chunk.size()) {
                    const uint64_t n=std::min<uint64_t>(chunk.size(),count-i);
                    check(cudaMemcpy(chunk.data(),basis+i,n*sizeof(F128),cudaMemcpyDeviceToHost));
                    write_host(chunk.data(),n);
                }
            }
            ring_file.close();
            if (!ring_file) {
                std::fprintf(stderr,"Cannot write ring switch proof: %s\n",path.c_str());
                return 1;
            }
        }
        check(cudaFree(challenge));
    }

    bitz_cuda::destroy(plan);
    if (out.ring.state) {
        if (out.ring.ood_point) check(cudaFree(const_cast<F128*>(out.ring.ood_point)));
        check(cudaFree(out.ring.claims));
        check(cudaFree(out.ring.state));
        check(cudaFree(const_cast<uint8_t*>(out.ring.statement)));
    }
    if (out.post.state) {
        if (out.post.timing) check(cudaFree(out.post.timing));
        check(cudaFree(out.post.messages));
        check(cudaFree(out.post.state));
        check(cudaFree(const_cast<uint8_t*>(out.post.statement)));
    }
    if (opening_columns) {
        check(cudaFree(opening_transcript));
        check(cudaFree(powers));
        check(cudaFree(column_sums));
        check(cudaFree(row_exponents));
    }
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
    if (handoff) check(cudaEventDestroy(handoff));
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(end));
    check(cudaStreamDestroy(stream));
}

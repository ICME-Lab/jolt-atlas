#include "commitment.cuh"
#include "commitment_math.cuh"
#include "commitment_handoff.cuh"
#include "duplex.cuh"
#include "fold_prefix.cuh"
#include "recursive_fold.cuh"
#include "opening_graph.cuh"
#include "opening_layout.cuh"
#include "dense_opening.cuh"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <cstdlib>
#include <random>
#include <memory>
#include <vector>

using namespace akita_cuda;
using U128 = unsigned __int128;
using I128 = __int128;

static void check(cudaError_t error) {
    if (error == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(error));
    std::exit(1);
}

template <typename T>
struct Buffer {
    T* ptr{};
    explicit Buffer(const std::vector<T>& host) {
        if (host.empty()) return;
        check(cudaMalloc(&ptr, host.size() * sizeof(T)));
        check(cudaMemcpy(ptr, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Buffer() { cudaFree(ptr); }
};

template <typename T>
static void compare(const char* label, const T* device, size_t length, const std::vector<T>& expected) {
    if (!device || length != expected.size()) {
        std::fprintf(stderr, "%s: output geometry differs\n", label);
        std::exit(1);
    }
    std::vector<T> output(length);
    check(cudaMemcpy(output.data(), device, output.size() * sizeof(T), cudaMemcpyDeviceToHost));
    auto mismatch = std::mismatch(output.begin(), output.end(), expected.begin());
    if (mismatch.first != output.end()) {
        std::fprintf(stderr, "%s: coefficient %zu differs, got %llu expected %llu\n", label,
                     size_t(mismatch.first - output.begin()), static_cast<unsigned long long>(*mismatch.first),
                     static_cast<unsigned long long>(*mismatch.second));
        std::exit(1);
    }
}

static uint64_t field(int value) {
    return value < 0 ? modulus - uint64_t(-value) : uint64_t(value);
}

static int balanced(uint64_t x, unsigned level, CommitmentDigits digits) {
    const I128 base = I128{1} << digits.log_basis;
    I128 threshold = modulus / 2;
    if (digits.count * digits.log_basis == 64)
        threshold = std::min(threshold, (base / 2 - 1) * (I128{UINT64_MAX} / (base - 1)));
    I128 value = x > threshold ? I128{x} - modulus : x;
    for (unsigned i = 0; i <= level; ++i) {
        I128 digit = value % base;
        if (digit < -base / 2) digit += base;
        if (digit >= base / 2) digit -= base;
        if (i == level) return int(digit);
        value = (value - digit) / base;
    }
    std::abort();
}

static std::vector<uint64_t> dot(const std::vector<uint64_t>& matrix,
                                 const std::vector<int>& values, CommitmentMatrix m, unsigned batch,
                                 bool negacyclic) {
    std::vector<uint64_t> output(size_t(batch) * m.rows * m.degree, 0);
    for (unsigned b = 0; b < batch; ++b) {
        for (unsigned row = 0; row < m.rows; ++row) {
            auto* result = output.data() + (size_t(b) * m.rows + row) * m.degree;
            for (unsigned col = 0; col < m.columns; ++col) {
                const auto* a = matrix.data() + (size_t(row) * m.columns + col) * m.degree;
                const auto* rhs = values.data() + (size_t(b) * m.columns + col) * m.degree;
                for (unsigned i = 0; i < m.degree; ++i) {
                    if (!a[i]) continue;
                    for (unsigned j = 0; j < m.degree; ++j) {
                        if (!rhs[j]) continue;
                        const unsigned index = (i + j) % m.degree;
                        const uint64_t product = U128(a[i]) * field(rhs[j]) % modulus;
                        const uint64_t term = negacyclic && i + j >= m.degree && product
                            ? modulus - product : product;
                        result[index] = (U128(result[index]) + term) % modulus;
                    }
                }
            }
        }
    }
    return output;
}

static std::vector<int> tensor_pack(const std::vector<int>& input, unsigned degree) {
    std::vector<int> result((input.size() + degree - 1) / degree * degree);
    const unsigned quarter = degree / 4;
    for (size_t i = 0; 2 * i < input.size(); ++i) {
        auto* dst = result.data() + (i / (2 * quarter)) * degree;
        const unsigned slot = i % (2 * quarter);
        const unsigned position = slot >= quarter ? slot + quarter : slot;
        dst[position] += input[2 * i];
        dst[position + quarter] += input[2 * i + 1];
        if (position >= quarter) dst[position - quarter] += input[2 * i + 1];
        else dst[position + degree - quarter] -= input[2 * i + 1];
    }
    return result;
}

static std::vector<uint8_t> pack(const std::vector<int>& digits, unsigned bits) {
    std::vector<uint8_t> bytes((digits.size() * bits + 7) / 8);
    for (size_t i = 0; i < digits.size(); ++i)
        for (unsigned b = 0; b < bits; ++b)
            bytes[(i * bits + b) / 8] |= ((unsigned(digits[i]) >> b) & 1) << ((i * bits + b) % 8);
    return bytes;
}

static std::vector<uint64_t> matrix(std::mt19937_64& random, unsigned d, unsigned rows, unsigned columns,
                                    bool sparse = false) {
    std::vector<uint64_t> result(size_t(d) * rows * columns);
    for (size_t i = 0; i < result.size(); ++i) {
        if (sparse && i % d != 0 && i % d != d - 1) continue;
        result[i] = i % 7 ? random() % modulus : modulus - 1;
    }
    return result;
}

static void run(unsigned degree, CommitmentDigits inner_digits, unsigned packed_bits, bool tensor,
                bool outer, bool quotient, bool graph, unsigned rows = 2, bool zero_last_block = false,
                unsigned positions = 2, bool split = false) {
    std::mt19937_64 random(0x16ba);
    constexpr unsigned blocks = 3;
    const unsigned width = positions * inner_digits.count;
    const auto host_inner = matrix(random, degree, rows, width, degree >= 256);
    Buffer<uint64_t> device_inner(host_inner);
    CommitmentSchedule schedule{{degree, rows, width, device_inner.ptr}, blocks, positions, inner_digits,
                                packed_bits, tensor};
    schedule.split_inner_matrix = split;
    constexpr unsigned outer_degree = 32, outer_rows = 2;
    const CommitmentDigits outer_digits{22, 3};
    const unsigned per_block = (degree / outer_degree) * rows * outer_digits.count;
    const unsigned outer_width = outer ? 2 * per_block : 1;
    const auto host_outer = matrix(random, outer_degree, outer_rows, outer_width);
    Buffer<uint64_t> device_outer(host_outer);
    const CommitmentSlice slices[] = {{0, 1}, {1, 3}};
    constexpr size_t outer_coeffs = 2 * outer_rows * outer_degree;
    const auto host_map0 = matrix(random, 64, 1, outer_coeffs);
    const auto host_map1 = matrix(random, 32, 1, 128);
    Buffer<uint64_t> device_map0(host_map0), device_map1(host_map1);
    const CommitmentCompression maps[] = {
        {{64, 1, outer_coeffs, device_map0.ptr}, quotient},
        {{32, 1, 128, device_map1.ptr}, quotient},
    };
    if (outer) {
        schedule.outer = {outer_degree, outer_rows, outer_width, device_outer.ptr};
        schedule.outer_digits = outer_digits;
        schedule.slices = slices;
        schedule.slice_count = 2;
        schedule.maps = maps;
        schedule.map_count = graph ? 2 : 0;
    }
    const size_t live = size_t(degree) * (positions * (blocks - unsigned(zero_last_block)) - 1) - 2;
    std::vector<uint64_t> dense(live);
    std::vector<int> digits(live);
    for (size_t i = 0; i < live; ++i) {
        dense[i] = i % 11 ? random() % modulus : modulus / 2 + i % 3;
        const int half = 1 << (packed_bits ? packed_bits - 1 : 2);
        digits[i] = int(random() % (2 * half)) - half;
    }
    const auto packed = pack(digits, packed_bits ? packed_bits : 3);
    if (tensor) digits = tensor_pack(digits, degree);

    std::vector<int> inner_rhs(size_t(blocks) * width * degree);
    for (unsigned block = 0; block < blocks; ++block)
        for (unsigned col = 0; col < width; ++col)
            for (unsigned k = 0; k < degree; ++k) {
                const size_t i = (size_t(block) * positions + col / inner_digits.count) * degree + k;
                const int packed_value = i < digits.size() ? digits[i] : 0;
                const uint64_t value = packed_bits ? field(packed_value) : i < live ? dense[i] : 0;
                inner_rhs[(size_t(block) * width + col) * degree + k] =
                    packed_bits && inner_digits.count == 1 ? packed_value
                    : balanced(value, col % inner_digits.count, inner_digits);
            }
    const auto expected_inner = dot(host_inner, inner_rhs, schedule.inner, blocks, true);
    Buffer<uint64_t> input_dense(dense);
    Buffer<uint8_t> input_digits(packed);
    const void* source = packed_bits ? static_cast<void*>(input_digits.ptr) : input_dense.ptr;
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CommitmentPlan* plan = nullptr;
    check(prepare_commitment(&plan, schedule, stream));
    if (graph) {
        cudaGraph_t captured;
        cudaGraphExec_t replay;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        check(record_commitment(plan, source, live, stream));
        check(cudaStreamEndCapture(stream, &captured));
        check(cudaGraphInstantiate(&replay, captured, 0));
        check(cudaGraphLaunch(replay, stream));
        check(cudaGraphLaunch(replay, stream));
        check(cudaStreamSynchronize(stream));
        check(cudaGraphExecDestroy(replay));
        check(cudaGraphDestroy(captured));
    } else {
        check(record_commitment(plan, source, live, stream));
        check(cudaStreamSynchronize(stream));
    }
    const auto view = commitment_view(plan);
    compare("inner", view.inner, view.inner_coefficients, expected_inner);
    auto expected_public = expected_inner;
    if (outer) {
        std::vector<int> outer_rhs(size_t(2) * outer_width * outer_degree);
        for (unsigned slice = 0; slice < 2; ++slice) {
            const unsigned begin = slices[slice].begin_block, end = slices[slice].end_block;
            for (unsigned block = begin; block < end; ++block)
                for (unsigned j = 0; j < per_block; ++j)
                    for (unsigned k = 0; k < outer_degree; ++k) {
                        const size_t source_index = (size_t(block) * rows + j / ((degree / outer_degree) * outer_digits.count))
                            * degree + ((j / outer_digits.count) % (degree / outer_degree)) * outer_degree + k;
                        const size_t i = ((size_t(slice) * outer_width + (block - begin) * per_block + j) * outer_degree + k);
                        outer_rhs[i] = balanced(expected_inner[source_index], j % outer_digits.count, outer_digits);
                    }
        }
        expected_public = dot(host_outer, outer_rhs, schedule.outer, schedule.slice_count, true);
        compare("outer", view.outer, view.outer_coefficients, expected_public);
        for (unsigned stage = 0; stage < schedule.map_count; ++stage) {
            std::vector<int> binary(expected_public.size() * 64);
            for (size_t i = 0; i < expected_public.size(); ++i) {
                const uint64_t x = expected_public[i] ? modulus - expected_public[i] : 0;
                for (unsigned bit = 0; bit < 64; ++bit)
                    binary[bit * expected_public.size() + i] = -int(x >> bit & 1);
            }
            const auto& m = stage ? host_map1 : host_map0;
            expected_public = dot(m, binary, maps[stage].matrix, 1, true);
            const auto& state = view.stages[stage];
            compare("compression digits", state.packed_negative_binary, state.packed_bytes, pack(binary, 1));
            compare("compression image", state.image, state.coefficients, expected_public);
            if (quotient) {
                auto expected_quotient = dot(m, binary, maps[stage].matrix, 1, false);
                for (size_t k = 0; k < expected_quotient.size(); ++k)
                    expected_quotient[k] = ((U128(expected_quotient[k]) + modulus - expected_public[k])
                        * (modulus / 2 + 1)) % modulus;
                compare("compression quotient", state.quotient, state.coefficients, expected_quotient);
            }
        }
    }
    compare("public payload", view.public_payload, view.public_coefficients, expected_public);
    free_commitment(plan);
    check(cudaStreamDestroy(stream));
}

static void synthetic_checks() {
    run(64, {22, 3}, 0, false, true, true, true);
    run(64, {1, 5}, 5, false, true, false, true);
    run(64, {3, 3}, 6, true, true, false, false);
    run(64, {1, 6}, 6, true, false, false, false);
    run(2048, {4, 16}, 0, false, false, false, false);
    // Width 69 exercises the periodic reduction in each column partition.
    run(128, {3, 3}, 6, true, true, true, true, 3, false, 23);
    run(256, {3, 3}, 6, true, true, false, true, 3, true);
    run(64, {4, 16}, 0, false, true, true, true, 1, false, 5, true);
    run(2048, {4, 16}, 0, false, false, false, true, 1, true, 2, true);
    run(256, {1, 3}, 3, false, true, true, true, 3, false, 69, true);
    std::puts("Akita CUDA commitment checks passed");
}


struct FileCase {
    CommitmentSchedule schedule{};
    size_t live{};
    std::vector<CommitmentSlice> slices;
    std::vector<CommitmentCompression> maps;
    std::vector<uint64_t> source, expected;

    void bind(const uint64_t* matrix) {
        schedule.inner.coefficients = matrix;
        if (!slices.empty()) schedule.outer.coefficients = matrix;
        schedule.slice_count = slices.size();
        schedule.slices = slices.data();
        schedule.map_count = maps.size();
        schedule.maps = maps.data();
        for (auto& map : maps) map.matrix.coefficients = matrix;
    }
};

class FixtureFile {
public:
    explicit FixtureFile(const char* path) : input(path, std::ios::binary) {
        char magic[8];
        read(magic, sizeof(magic));
        if (std::memcmp(magic, "AKCMT002", sizeof(magic))) throw std::runtime_error("invalid commitment fixture version");
        matrix_capacity = size(16u << 20);
        const size_t stored = size(matrix_capacity);
        const unsigned count = size(64);
        if (!matrix_capacity || !count || (stored && stored != matrix_capacity))
            throw std::runtime_error("invalid commitment fixture matrix extent");
        matrix = fields(stored);
        cases.reserve(count);
        for (unsigned i = 0; i < count; ++i) cases.push_back(read_case());
        if (input.peek() != EOF) throw std::runtime_error("extra data in commitment fixture");
    }

    size_t matrix_capacity{};
    std::vector<uint64_t> matrix;
    std::vector<FileCase> cases;

private:
    std::ifstream input;

    void read(void* data, size_t count) {
        if (!input.read(static_cast<char*>(data), count)) throw std::runtime_error("truncated commitment fixture");
    }

    uint64_t word() {
        uint8_t bytes[8];
        read(bytes, sizeof(bytes));
        uint64_t value = 0;
        for (unsigned i = 0; i < 8; ++i) value |= uint64_t(bytes[i]) << (8 * i);
        return value;
    }

    size_t size(size_t limit) {
        const uint64_t value = word();
        if (value > limit) throw std::runtime_error("commitment fixture dimension exceeds its limit");
        return size_t(value);
    }

    std::vector<uint64_t> fields(size_t count) {
        std::vector<uint64_t> result(count);
        for (auto& value : result) {
            value = word();
            if (value >= modulus) throw std::runtime_error("noncanonical commitment fixture coefficient");
        }
        return result;
    }

    CommitmentMatrix shape() {
        const unsigned d = size(2048), rows = size(UINT32_MAX), columns = size(UINT32_MAX);
        if (d && (!rows || columns > matrix_capacity / (size_t(d) * rows)))
            throw std::runtime_error("commitment fixture exceeds the public matrix prefix");
        return {d, rows, columns, nullptr};
    }

    FileCase read_case() {
        FileCase result;
        auto& s = result.schedule;
        s.inner = shape();
        s.outer = shape();
        s.blocks = size(UINT32_MAX);
        s.positions_per_block = size(UINT32_MAX);
        s.inner_digits = {unsigned(size(64)), unsigned(size(16))};
        s.outer_digits = {unsigned(size(64)), unsigned(size(16))};
        s.recursive_digit_bits = size(8);
        s.tensor_pack_ext2 = size(1);
        result.live = size(size_t{1} << 32);
        const unsigned slices = size(64), maps = size(8);
        const size_t source = size(1u << 20), expected = size(1u << 20);
        if ((source == 0) != (expected == 0) || (source && (source != result.live || s.recursive_digit_bits)))
            throw std::runtime_error("invalid embedded commitment oracle");
        for (unsigned i = 0; i < slices; ++i)
            result.slices.push_back({unsigned(size(s.blocks)), unsigned(size(s.blocks))});
        for (unsigned i = 0; i < maps; ++i) result.maps.push_back({shape(), bool(size(1))});
        result.source = fields(source);
        result.expected = fields(expected);
        return result;
    }
};

__device__ uint64_t fixture_random(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

template <typename T>
__global__ void fill_fixture(T* source, size_t count, uint64_t seed) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const uint64_t x = fixture_random(i + seed);
    if constexpr (sizeof(T) == 8) source[i] = x >= modulus ? x - modulus : x;
    else source[i] = uint8_t(x);
}

static void run_fixture(const char* path, unsigned samples, int limb_case = -1) {
    FixtureFile fixture(path);
    const bool compare_limbs = limb_case >= 0;
    if (compare_limbs && size_t(limb_case) >= fixture.cases.size())
        throw std::runtime_error("missing requested limb benchmark case");
    if (samples ? !fixture.matrix.empty() : fixture.matrix.empty())
        throw std::runtime_error("wrong public matrix for the requested command");
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    uint64_t* matrix = nullptr;
    const size_t matrix_bytes = fixture.matrix_capacity * sizeof(uint64_t);
    check(cudaMalloc(&matrix, matrix_bytes));
    if (samples) {
        constexpr unsigned block = 256;
        fill_fixture<<<dim3((fixture.matrix_capacity + block - 1) / block), block, 0, stream>>>(
            matrix, fixture.matrix_capacity, 0xa0761d6478bd642full);
        check(cudaGetLastError());
    } else {
        check(cudaMemcpyAsync(matrix, fixture.matrix.data(), matrix_bytes, cudaMemcpyHostToDevice, stream));
    }
    check(cudaStreamSynchronize(stream));
    std::vector<std::vector<uint64_t>> reference_rows;
    std::vector<std::vector<uint8_t>> reference_digits;
    for (size_t index = 0; index < (compare_limbs ? 3 : fixture.cases.size()); ++index) {
        auto& c = fixture.cases[compare_limbs ? size_t(limb_case) : index];
        if (compare_limbs) {
            // Keep a same-budget baseline, then give both CUDA paths the same larger budget.
            c.schedule.split_inner_matrix = index == 2;
            c.schedule.inner_scratch_bytes = index ? size_t{1} << 30 : 0;
        }
        if (samples ? !c.expected.empty() : c.expected.empty())
            throw std::runtime_error("wrong fixture type for the requested command");
        c.bind(matrix);
        size_t before{}, capacity{}, during{};
        check(cudaMemGetInfo(&before, &capacity));
        const unsigned bits = c.schedule.recursive_digit_bits;
        const size_t source_bytes = bits ? (c.live * bits + 7) / 8 : c.live * 8;
        void* device_source = nullptr;
        check(cudaMalloc(&device_source, source_bytes));
        if (!samples) {
            check(cudaMemcpyAsync(device_source, c.source.data(), source_bytes, cudaMemcpyHostToDevice, stream));
        } else {
            constexpr unsigned block = 256;
            if (bits) fill_fixture<<<dim3((source_bytes+block-1)/block), block, 0, stream>>>(
                static_cast<uint8_t*>(device_source), source_bytes, 0x9e3779b97f4a7c15ull);
            else fill_fixture<<<dim3((c.live+block-1)/block), block, 0, stream>>>(
                static_cast<uint64_t*>(device_source), c.live, 0x9e3779b97f4a7c15ull);
            check(cudaGetLastError());
        }
        check(cudaStreamSynchronize(stream));
        CommitmentPlan* plan = nullptr;
        const auto started = std::chrono::steady_clock::now();
        check(prepare_commitment(&plan, c.schedule, stream));
        check(cudaStreamSynchronize(stream));
        const double prepare_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - started).count();
        if (!samples) {
            check(record_commitment(plan, device_source, c.live, stream));
            check(cudaStreamSynchronize(stream));
            const auto view = commitment_view(plan);
            compare("Akita upstream public commitment", view.public_payload, view.public_coefficients, c.expected);
            std::puts("Akita upstream CPU commitment matches CUDA");
        } else {
            cudaEvent_t start;
            CommitmentEvents events{};
            check(cudaEventCreate(&start));
            check(cudaEventCreate(&events.after_inner));
            check(cudaEventCreate(&events.after_outer));
            check(cudaEventCreate(&events.after_compression));
            CommitmentTileEvents tile{};
            const cudaEvent_t* tile_events[] = {&tile.begin, &tile.after_forward, &tile.after_products, &tile.after_reconstruct};
            if (compare_limbs) {
                for (auto* event : {&tile.begin, &tile.after_forward, &tile.after_products, &tile.after_reconstruct})
                    check(cudaEventCreate(event));
                events.inner_tile = &tile;
            }
            cudaGraph_t graph;
            cudaGraphExec_t executable;
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            check(record_commitment(plan, device_source, c.live, stream, &events));
            check(cudaStreamEndCapture(stream, &graph));
            check(cudaGraphInstantiate(&executable, graph, 0));
            for (unsigned i = 0; i < 2; ++i) check(cudaGraphLaunch(executable, stream));
            check(cudaStreamSynchronize(stream));
            check(cudaMemGetInfo(&during, &capacity));
            const size_t resident = before > during ? before - during : 0;
            std::printf("case=%zu live=%zu ring=%u packed_bits=%u tensor=%u matrix_prepare_ms=%.6f "
                        "matrix_bytes=%zu source_bytes=%zu commitment_resident_bytes=%zu\n",
                        index, c.live, c.schedule.inner.degree, bits, unsigned(c.schedule.tensor_pack_ext2),
                        prepare_ms, matrix_bytes, source_bytes, resident);
            if (compare_limbs)
                std::printf("case=%zu split=%u inner_scratch_budget=%zu\n",
                            index, unsigned(c.schedule.split_inner_matrix), c.schedule.inner_scratch_bytes);
            for (unsigned i = 0; i < samples; ++i) {
                check(cudaEventRecord(start, stream));
                check(cudaGraphLaunch(executable, stream));
                check(cudaEventSynchronize(events.after_compression));
                float a, b, compression, total;
                check(cudaEventElapsedTime(&a, start, events.after_inner));
                check(cudaEventElapsedTime(&b, events.after_inner, events.after_outer));
                check(cudaEventElapsedTime(&compression, events.after_outer, events.after_compression));
                check(cudaEventElapsedTime(&total, start, events.after_compression));
                std::printf("case=%zu sample=%u inner_ms=%.6f outer_ms=%.6f compression_ms=%.6f total_ms=%.6f\n",
                            index, i + 1, a, b, compression, total);
                if (compare_limbs) {
                    float forward, products, reconstruct;
                    check(cudaEventElapsedTime(&forward, tile.begin, tile.after_forward));
                    check(cudaEventElapsedTime(&products, tile.after_forward, tile.after_products));
                    check(cudaEventElapsedTime(&reconstruct, tile.after_products, tile.after_reconstruct));
                    std::printf("case=%zu sample=%u tile_forward_ms=%.6f tile_products_ms=%.6f tile_inverse_crt_ms=%.6f\n",
                                index, i + 1, forward, products, reconstruct);
                }
            }
            std::fflush(stdout);
            check(cudaStreamSynchronize(stream));
            check(cudaGraphExecDestroy(executable));
            check(cudaGraphDestroy(graph));
            check(cudaEventDestroy(start));
            check(cudaEventDestroy(events.after_inner));
            check(cudaEventDestroy(events.after_outer));
            check(cudaEventDestroy(events.after_compression));
            if (compare_limbs) {
                for (const auto* event : tile_events) check(cudaEventDestroy(*event));
                const auto view = commitment_view(plan);
                size_t row = 0, digits = 0;
                const auto verify = [index](const char* label, const auto* data, size_t count,
                                            auto& references, size_t& slot) {
                    if (!data) return;
                    if (index == 0) {
                        auto& reference = references.emplace_back(count);
                        check(cudaMemcpy(reference.data(), data, count * sizeof(*data), cudaMemcpyDeviceToHost));
                    } else {
                        compare(label, data, count, references.at(slot));
                    }
                    ++slot;
                };
                verify("full-size inner commitment", view.inner, view.inner_coefficients, reference_rows, row);
                verify("full-size outer commitment", view.outer, view.outer_coefficients, reference_rows, row);
                for (unsigned stage = 0; stage < view.stage_count; ++stage) {
                    const auto& map = view.stages[stage];
                    verify("full-size compression image", map.image, map.coefficients, reference_rows, row);
                    verify("full-size compression quotient", map.quotient, map.coefficients, reference_rows, row);
                    verify("full-size compression digits", map.packed_negative_binary, map.packed_bytes, reference_digits, digits);
                }
                if (index != 0)
                    std::printf("case=%zu full-size commitment and intermediates match baseline\n", index);
            }
        }
        free_commitment(plan);
        check(cudaFree(device_source));
    }
    check(cudaFree(matrix));
    check(cudaStreamDestroy(stream));
}

__global__ void probe_handoff(const WitnessBindingRecords* records, uint64_t* output) {
    DuplexWarp transcript(records->transcript);
    Ext challenge{};
    const bool good = transcript.challenge(challenge);
    if (threadIdx.x == 0) {
        output[0] = challenge.c0;
        output[1] = challenge.c1;
        output[2] = good;
    }
}

static void check_ring_rhs_and_fold(WitnessBindingRecords* device, const WitnessBindingRecords& host,
                                    const WitnessBindingPlan* binding, const Duplex* seed) {
    const std::vector<RingRhsRow> rows{{0, 4, false}, {4, 2, true}, {6, 2, false}};
    const std::vector<uint64_t> input{1, modulus - 1, 17, 41, 0, 0, 3, modulus - 17};
    Buffer<RingRhsRow> device_rows(rows);
    Buffer<uint64_t> rhs(input);
    Buffer<Ext> powers(std::vector<Ext>(4)), partials(std::vector<Ext>(rows.size())),
        claim(std::vector<Ext>(1)), opening(std::vector<Ext>(1));
    check(record_ring_rhs_claim(device, 2, rhs.ptr, input.size(), device_rows.ptr, rows.size(),
                                4, powers.ptr, partials.ptr, claim.ptr, nullptr));
    check(cudaDeviceSynchronize());
    Ext expected{};
    for (unsigned i = 0; i < rows.size(); ++i) {
        Ext dot{};
        for (unsigned k = rows[i].width; k-- > 0;) dot = dot * host.alpha + Ext{input[rows[i].offset + k], 0};
        Ext eq{1, 0};
        for (unsigned k = 0; k < 2; ++k)
            eq = eq * ((i >> k & 1) ? host.tau1[k] : Ext{1, 0} - host.tau1[k]);
        expected = expected + eq * dot;
    }
    Ext actual{};
    check(cudaMemcpy(&actual, claim.ptr, sizeof(actual), cudaMemcpyDeviceToHost));
    if (actual.c0 != expected.c0 || actual.c1 != expected.c1)
        throw std::runtime_error("ring-switch RHS evaluation differs");

    // The composed small fixture uses the zero relation so it can exercise the
    // native handoff without a separate upstream relation compiler.
    check(cudaMemset(rhs.ptr, 0, input.size() * sizeof(uint64_t)));
    check(record_ring_rhs_claim(device, 2, rhs.ptr, input.size(), device_rows.ptr, rows.size(),
                                4, powers.ptr, partials.ptr, claim.ptr, nullptr));
    Buffer<Stage1Records> first(std::vector<Stage1Records>(1));
    Buffer<Stage2Records> second(std::vector<Stage2Records>(1));
    FoldPrefixPlan* fold = nullptr;
    const auto source = reinterpret_cast<const Stage1Source*>(
        reinterpret_cast<const uint8_t*>(device) + offsetof(WitnessBindingRecords, source));
    check(build_fold_prefix(&fold, {64, 3, 6, 8}, {}, source, {claim.ptr, opening.ptr},
                            first.ptr, second.ptr));
    check(launch_fold_prefix(fold, nullptr));
    check(cudaDeviceSynchronize());
    Stage2Records end{};
    check(cudaMemcpy(&end, second.ptr, sizeof(end), cudaMemcpyDeviceToHost));
    if (!end.success || !end.proof_size) throw std::runtime_error("GPU binding to fold prefix failed");
    free_fold_prefix(fold);

    const WitnessSegment segment{0, 64, host.source.digits, 64, WitnessEncoding::PackedSigned, 0, 0, 3};
    WitnessPlan* witness = nullptr;
    check(prepare_witness(&witness, &segment, 1, 64, 3, nullptr));
    Buffer<uint8_t> proof(std::vector<uint8_t>(witness_binding_capacity(binding)));
    RecursiveFoldPlan* recursive = nullptr;
    const RecursiveFoldInput fold_input{witness, binding, seed, rhs.ptr, device_rows.ptr,
        input.size(), unsigned(rows.size()), 4, {64, 3, 6, 8}, {}, {nullptr, opening.ptr}};
    WitnessPlan* mismatched = nullptr;
    check(prepare_witness(&mismatched, &segment, 1, 64, 4, nullptr));
    auto wrong_width = fold_input;
    wrong_width.witness = mismatched;
    wrong_width.stage1.digit_bits = 4;
    const auto wrong = build_recursive_fold(&recursive, wrong_width,
        {proof.ptr, witness_binding_capacity(binding), device, first.ptr, second.ptr});
    if (wrong != cudaErrorInvalidValue || recursive) throw std::runtime_error("fold accepted a different packed digit width");
    free_witness(mismatched);
    check(build_recursive_fold(&recursive, fold_input,
        {proof.ptr, witness_binding_capacity(binding), device, first.ptr, second.ptr}));
    check(launch_recursive_fold(recursive, nullptr));
    check(cudaDeviceSynchronize());
    Stage2Records replay{};
    check(cudaMemcpy(&replay, second.ptr, sizeof(replay), cudaMemcpyDeviceToHost));
    if (!replay.success || replay.proof_size != end.proof_size ||
        std::memcmp(replay.proof, end.proof, end.proof_size) ||
        std::memcmp(&replay.transcript, &end.transcript, sizeof(Duplex)))
        throw std::runtime_error("captured witness-to-fold graph differs from separate GPU launches");

    const uint64_t invalid = 1;
    check(cudaMemcpy(rhs.ptr + 4, &invalid, sizeof(invalid), cudaMemcpyHostToDevice));
    check(launch_recursive_fold(recursive, nullptr));
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(&replay, second.ptr, sizeof(replay), cudaMemcpyDeviceToHost));
    if (replay.success || replay.proof_size) throw std::runtime_error("fold consumed a rejected relation");
    free_recursive_fold(recursive);
    free_witness(witness);
}

static void check_ring_products() {
    constexpr unsigned degree = 64, rows = 2, columns = 3;
    std::vector<uint64_t> matrix(rows * columns * degree);
    std::vector<int64_t> input(columns * degree);
    std::vector<uint64_t> low(rows * degree), high(rows * degree);
    for (size_t i = 0; i < matrix.size(); ++i)
        matrix[i] = (i & 1) ? modulus - 1 - i : i * UINT64_C(2718281828459);
    for (size_t i = 0; i < input.size(); ++i) input[i] = int(i % 23) - 11;
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned c = 0; c < columns; ++c)
            for (unsigned a = 0; a < degree; ++a)
                for (unsigned b = 0; b < degree; ++b) {
                    const uint64_t x = matrix[(r * columns + c) * degree + a];
                    const int64_t y = input[c * degree + b];
                    const uint64_t field = y < 0 ? modulus - uint64_t(-y) : uint64_t(y);
                    auto& result = (a + b < degree ? low : high)[r * degree + (a + b) % degree];
                    result = add(result, reduce(wide(x, field)));
                }
    Buffer<uint64_t> a(matrix), result(low), negacyclic(low);
    Buffer<int64_t> b(input);
    for (auto mode : {RingProduct::Cyclic, RingProduct::Negacyclic, RingProduct::Quotient}) {
        RingProductPlan* plan = nullptr;
        check(prepare_ring_product(&plan, {degree, rows, columns, a.ptr}, 11, mode, nullptr));
        check(record_ring_product(plan, b.ptr, result.ptr, nullptr,
            mode == RingProduct::Quotient ? negacyclic.ptr : nullptr));
        std::vector<uint64_t> received(low.size()), reduced(low.size());
        check(cudaMemcpy(received.data(), result.ptr, low.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        if (mode == RingProduct::Quotient)
            check(cudaMemcpy(reduced.data(), negacyclic.ptr, low.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < low.size(); ++i) {
            const auto expected = mode == RingProduct::Quotient ? high[i] :
                mode == RingProduct::Cyclic ? add(low[i], high[i]) : sub(low[i], high[i]);
            if (received[i] != expected || (mode == RingProduct::Quotient && reduced[i] != sub(low[i], high[i])))
                throw std::runtime_error("ring switch product differs from the direct convolution");
        }
        free_ring_product(plan);
    }
}

static void check_opening_graph() {
    constexpr unsigned degree = 32, positions = 2, live = degree * positions, variables = 6;
    constexpr size_t packed_bytes = (3 * live + 7) / 8;
    Buffer<uint64_t> root(std::vector<uint64_t>(live, 0)), matrix(std::vector<uint64_t>(live, 1));
    Buffer<uint64_t> payload(std::vector<uint64_t>(1, 0));
    Buffer<RingRhsRow> rhs(std::vector<RingRhsRow>{{0, 1, true}});
    Buffer<int64_t> response(std::vector<int64_t>(live, 0));
    Buffer<uint8_t> digits(std::vector<uint8_t>(live + packed_bytes, 0));
    Buffer<Ext> opening(std::vector<Ext>(1)), row(std::vector<Ext>(1));
    Buffer<FoldTerm> challenge(std::vector<FoldTerm>(1));
    Buffer<WitnessBindingRecords> binding_out(std::vector<WitnessBindingRecords>(1));
    Buffer<Stage1Records> first(std::vector<Stage1Records>(1));
    Buffer<Stage2Records> second(std::vector<Stage2Records>(1));
    Duplex initial{};
    initial.squeeze = 17;
    Buffer<Duplex> seed(std::vector<Duplex>{initial});

    CommitmentPlan* commitment = nullptr;
    check(prepare_commitment(&commitment, {{degree, 1, positions, matrix.ptr}, 1, positions, {1, 3}, 3, true}, nullptr));
    WitnessBindingPlan* binding = nullptr;
    check(prepare_witness_binding(&binding, commitment, {degree, 3, 0, 0, variables, 0}));
    Buffer<uint8_t> binding_proof(std::vector<uint8_t>(witness_binding_capacity(binding)));

    const WitnessSegment segment{0, live, digits.ptr, live, WitnessEncoding::SignedDigits, 0, 0, 3};
    WitnessPlan* witness = nullptr;
    check(prepare_witness(&witness, &segment, 1, live, 3, nullptr));
    const FoldSearchResponse job{{root.ptr, live, nullptr, nullptr, 0, 1, positions, degree, 1, 3, false}, 0, response.ptr};
    const FoldSearchGroup group{{degree, degree, 1, 0, 1, 1, 6}, challenge.ptr, &job, 1, {0, 0, {}, false}};
    OpeningLevel level{};
    level.transcript = seed.ptr;
    level.opening_payload = payload.ptr;
    level.payload_fields = 1;
    level.groups = &group;
    level.group_count = 1;
    level.grind_blocks = 4;
    level.row_coefficients = row.ptr;
    level.row_count = 1;
    level.fold = {witness, binding, nullptr, payload.ptr, rhs.ptr, 1, 1, 1,
                  {live, 3, variables, 8}, {}, {nullptr, opening.ptr}};
    level.output = {binding_proof.ptr, witness_binding_capacity(binding), binding_out.ptr, first.ptr, second.ptr};
    level.output.next_witness = digits.ptr + live;
    level.output.next_witness_capacity = packed_bytes;
    TerminalOpeningInput terminal{};
    terminal.opening.ring_bits = 5;
    terminal.stream = {degree, degree, 1, 0, 1, 1, 6};
    terminal.bounds = {0, 0, {}, false, 0, 2, live / 8};
    terminal.positions = positions;
    terminal.blocks = terminal.inner_digit_planes = 1;
    terminal.inner_digit_bits = 3;
    terminal.grind_blocks = 4;

    AkitaOpeningPlan* plan = nullptr;
    check(build_opening_graph(&plan, &level, 1, terminal, nullptr));
    check(launch_opening_graph(plan, nullptr));
    OpeningWireRecords proof{};
    check(cudaMemcpy(&proof, opening_records(plan), sizeof(proof), cudaMemcpyDeviceToHost));
    if (!proof.success || !proof.size || proof.size > opening_capacity(plan) || !opening_bytes(plan))
        throw std::runtime_error("synthetic opening graph failed");

    check(cudaMemset(digits.ptr, 4, 1));
    check(launch_opening_graph(plan, nullptr));
    check(cudaMemcpy(&proof, opening_records(plan), sizeof(proof), cudaMemcpyDeviceToHost));
    OpeningLevelStatus rejected{};
    check(read_opening_level_status(plan, 0, rejected));
    if (proof.success || proof.size || !rejected.fold_search || rejected.binding || rejected.stage1 || rejected.stage2)
        throw std::runtime_error("invalid witness reached recursive binding");
    check(cudaMemset(digits.ptr, 0, 1));

    const uint64_t inconsistent_rhs = 1;
    check(cudaMemcpy(payload.ptr, &inconsistent_rhs, sizeof(inconsistent_rhs), cudaMemcpyHostToDevice));
    check(launch_opening_graph(plan, nullptr));
    check(cudaMemcpy(&proof, opening_records(plan), sizeof(proof), cudaMemcpyDeviceToHost));
    if (proof.success || proof.size) throw std::runtime_error("failed relation emitted a proof");
    free_opening_graph(plan);
    free_witness(witness);
    free_witness_binding(binding);
    free_commitment(commitment);
}

static void check_binding(const char* path, bool split = false) {
    check_ring_products();
    check_opening_graph();
    std::ifstream fixture(path, std::ios::binary);
    const auto read = [&](auto* pointer, size_t count) {
        if (!fixture.read(reinterpret_cast<char*>(pointer), sizeof(*pointer) * count))
            throw std::runtime_error("truncated witness-binding fixture");
    };
    char magic[8];
    read(magic, sizeof(magic));
    if (std::memcmp(magic, "AKBND001", sizeof(magic))) throw std::runtime_error("invalid witness-binding fixture");
    uint64_t count{};
    read(&count, 1);
    if (!count || count > 16) throw std::runtime_error("invalid witness-binding fixture count");

    constexpr unsigned degree = 32;
    std::vector<uint64_t> identity(degree), zero_probe(3);
    identity.front() = 1;
    Buffer<uint64_t> device_matrix(identity), probe(zero_probe);
    std::vector<int> digits(2 * degree);
    for (unsigned i = 0; i < digits.size(); ++i) digits[i] = int((i * 5 + 3) % 8) - 4;
    Buffer<uint8_t> device_witness(pack(digits, 3));
    Duplex seed{};
    seed.squeeze = 17;
    Buffer<Duplex> device_seed(std::vector<Duplex>{seed});
    Buffer<WitnessBindingRecords> output(std::vector<WitnessBindingRecords>(1));
    const CommitmentMatrix m{degree, 1, 1, device_matrix.ptr};
    const CommitmentSlice slices[] = {{0, 1}, {1, 2}};

    for (unsigned i = 0; i < count; ++i) {
        uint64_t e[7];
        read(e, 7);
        if (e[0] > degree || e[1] > 57 || e[2] > 57 || e[3] > 57 ||
            e[4] > 32 || e[5] > 32 || e[6] > 1024)
            throw std::runtime_error("invalid witness-binding fixture geometry");
        const WitnessBindingSchedule schedule{unsigned(e[0]), unsigned(e[1]), unsigned(e[2]),
                                               unsigned(e[3]), unsigned(e[4]), unsigned(e[5])};
        std::vector<uint8_t> expected(e[6]);
        std::vector<uint64_t> challenges((e[4] ? 2 : 0) + 2 * (e[4] + e[5]) + 2);
        read(expected.data(), expected.size());
        read(challenges.data(), challenges.size());

        CommitmentSchedule c{m, 2, 1, {1, 3}, 3, false};
        c.split_inner_matrix = split;
        if (!schedule.terminal_tail_fields) {
            c.outer = m;
            c.outer_digits = {1, 3};
            c.slices = slices;
            c.slice_count = 2;
        }
        CommitmentPlan* commitment = nullptr;
        WitnessBindingPlan* binding = nullptr;
        check(prepare_commitment(&commitment, c, nullptr));
        check(prepare_witness_binding(&binding, commitment, schedule));
        const size_t capacity = witness_binding_capacity(binding);
        Buffer<uint8_t> proof(std::vector<uint8_t>(capacity, 0));
        check(record_witness_binding(binding, device_witness.ptr, digits.size(), device_seed.ptr,
                                     proof.ptr, capacity, output.ptr, nullptr));
        probe_handoff<<<1, 32>>>(output.ptr, probe.ptr);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());

        WitnessBindingRecords records{};
        check(cudaMemcpy(&records, output.ptr, sizeof(records), cudaMemcpyDeviceToHost));
        if (!records.success) throw std::runtime_error("witness binding rejected the fixture");
        compare("Akita witness-binding wire", proof.ptr, records.proof_bytes, expected);
        std::vector<uint64_t> actual;
        const auto append = [&](Ext value) {
            actual.push_back(value.c0);
            actual.push_back(value.c1);
        };
        if (schedule.tau0_count) {
            append(records.alpha);
            for (unsigned k = 0; k < schedule.tau0_count; ++k) append(records.tau0[k]);
            for (unsigned k = 0; k < schedule.tau1_count; ++k) append(records.tau1[k]);
        }
        uint64_t after[3]{};
        check(cudaMemcpy(after, probe.ptr, sizeof(after), cudaMemcpyDeviceToHost));
        append(Ext{after[0], after[1]});
        if (!after[2] || actual != challenges)
            throw std::runtime_error("Akita ring-switch challenge or subsequent transcript differs");
        if (schedule.tau0_count == 6 && schedule.tau1_count == 2)
            check_ring_rhs_and_fold(output.ptr, records, binding, device_seed.ptr);
        free_witness_binding(binding);
        free_commitment(commitment);
    }
    if (fixture.peek() != EOF) throw std::runtime_error("extra witness-binding fixture data");
    std::printf("Akita upstream witness-binding wire and challenges match CUDA (split=%u)\n", unsigned(split));
}

struct OpeningFixture {
    OpeningLayout layout;
    std::vector<uint64_t> matrix, polynomial, preamble, payload;
    std::vector<Ext> point_and_value;
    std::vector<uint8_t> indices, digest_prefix;
};

static OpeningFixture read_opening_fixture(const char* layout_path, const char* path) {
    OpeningFixture fixture;
    std::ifstream layout(layout_path);
    if (!layout || !read_opening_layout(layout, fixture.layout) ||
        fixture.layout.variables < (fixture.layout.onehot_k ? 4u : 1u) ||
        fixture.layout.variables > (fixture.layout.onehot_k ? 35u : 29u) ||
        fixture.layout.levels.front().groups.empty() ||
        fixture.layout.levels.front().groups.front().source_length != (size_t{1} << fixture.layout.variables))
        throw std::runtime_error("invalid opening layout");
    std::ifstream input(path, std::ios::binary);
    const auto read = [&](void* dst, size_t bytes) {
        if (!input.read(static_cast<char*>(dst), bytes)) throw std::runtime_error("truncated opening fixture");
    };
    char magic[8];
    read(magic, sizeof(magic));
    const bool device_digest = !std::memcmp(magic, fixture.layout.onehot_k ? "AK1HOT17" : "AKDENSE2", sizeof(magic));
    if (!device_digest && (fixture.layout.onehot_k || std::memcmp(magic, "AKDENSE1", sizeof(magic))))
        throw std::runtime_error("invalid opening fixture version");
    uint64_t header[4];
    read(header, sizeof(header));
    const auto vars = fixture.layout.variables;
    if (header[0] != vars || !header[1] || header[1] > (1ull << 31) ||
        !header[2] || header[2] > (1ull << 20) || !header[3] || header[3] > (1ull << 20))
        throw std::runtime_error("invalid opening fixture geometry");
    const auto words = [&](std::vector<uint64_t>& data, size_t size, bool canonical) {
        data.resize(size);
        read(data.data(), size * sizeof(uint64_t));
        if (canonical && std::any_of(data.begin(), data.end(), [](auto x) { return x >= modulus; }))
            throw std::runtime_error("noncanonical opening fixture coefficient");
    };
    words(fixture.matrix, header[1], true);
    if (fixture.layout.onehot_k) {
        fixture.indices.resize((size_t{1} << vars) / fixture.layout.onehot_k);
        read(fixture.indices.data(), fixture.indices.size());
        if (std::any_of(fixture.indices.begin(), fixture.indices.end(),
            [&](auto index) { return index >= fixture.layout.onehot_k && index != UINT8_MAX; }))
            throw std::runtime_error("invalid one-hot fixture index");
    } else {
        words(fixture.polynomial, size_t{1} << vars, true);
    }
    std::vector<uint64_t> claim;
    words(claim, 2 * (vars + 1), true);
    fixture.point_and_value.resize(vars + 1);
    for (unsigned i = 0; i <= vars; ++i) fixture.point_and_value[i] = {claim[2*i], claim[2*i+1]};
    words(fixture.preamble, header[2], false);
    words(fixture.payload, header[3], true);
    if (device_digest) {
        uint64_t length{};
        read(&length, sizeof(length));
        if (!length || length > (1ull << 20)) throw std::runtime_error("invalid digest prefix size");
        fixture.digest_prefix.resize(length);
        read(fixture.digest_prefix.data(), length);
    }
    if (input.peek() != EOF) throw std::runtime_error("extra data in opening fixture");
    return fixture;
}

static void run_opening_fixture(const OpeningFixture& fixture, const char* proof_path) {
    Buffer<uint64_t> matrix(fixture.matrix), source(fixture.polynomial);
    Buffer<uint8_t> indices(fixture.indices);
    Buffer<Ext> claim(fixture.point_and_value);
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CommitmentPlan* root{};
    check(prepare_root_commitment(&root, fixture.layout, matrix.ptr, fixture.matrix.size(), stream));
    const std::unique_ptr<CommitmentPlan, decltype(&free_commitment)> root_owner(root, free_commitment);
    const auto commitment = commitment_view(root);
    const OpeningInput input{matrix.ptr, fixture.matrix.size(), commitment, source.ptr, claim.ptr,
        claim.ptr + fixture.layout.variables, fixture.preamble.data(), unsigned(fixture.preamble.size()), false, indices.ptr,
        fixture.digest_prefix.empty() ? nullptr : fixture.digest_prefix.data(), unsigned(fixture.digest_prefix.size())};
    OpeningPlan* plan{};
    check(build_opening(&plan, fixture.layout, input, stream));
    const std::unique_ptr<OpeningPlan, decltype(&free_opening)> owner(plan, free_opening);
    const auto* graph = opening_graph(plan);

    cudaEvent_t begin{}, committed{}, end{};
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&committed));
    check(cudaEventCreate(&end));
    const void* root_source = fixture.layout.onehot_k ? static_cast<const void*>(indices.ptr) : source.ptr;
    check(cudaEventRecord(begin, stream));
    check(record_commitment(root, root_source, size_t{1} << fixture.layout.variables, stream));
    check(cudaEventRecord(committed, stream));
    check(launch_opening_graph(graph, stream));
    check(cudaEventRecord(end, stream));
    check(cudaStreamSynchronize(stream));

    float commit_ms{}, opening_ms{};
    check(cudaEventElapsedTime(&commit_ms, begin, committed));
    check(cudaEventElapsedTime(&opening_ms, committed, end));
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(committed));
    check(cudaEventDestroy(end));
    compare("opening root commitment", commitment.public_payload, commitment.public_coefficients, fixture.payload);
    OpeningWireRecords result{};
    check(cudaMemcpy(&result, opening_records(graph), sizeof(result), cudaMemcpyDeviceToHost));
    if (!result.success || !result.size || result.size > opening_capacity(graph)) {
        for (unsigned i = 0; i < fixture.layout.levels.size(); ++i) {
            OpeningLevelStatus status{};
            check(read_opening_level_status(graph, i, status));
            if (status.payload && status.fold_search && status.binding && status.stage1 && status.stage2 &&
                (!status.has_stage3 || status.stage3))
                continue;
            std::fprintf(stderr, "Fold %u: payload=%u search=%u binding=%u stage1=%u stage2=%u",
                i, status.payload, status.fold_search, status.binding, status.stage1, status.stage2);
            if (status.has_stage3) std::fprintf(stderr, " stage3=%u", status.stage3);
            std::fputc('\n', stderr);
            break;
        }
        throw std::runtime_error("CUDA opening graph did not produce a proof");
    }
    for (unsigned i = 0; i < fixture.layout.levels.size(); ++i) {
        OpeningLevelStatus status{};
        check(read_opening_level_status(graph, i, status));
        std::printf("fold=%u search_ms=%.3f trials=%u\n", i, status.fold_search_ns / 1e6, status.fold_trials);
    }
    std::vector<uint8_t> bytes(result.size);
    check(cudaMemcpy(bytes.data(), opening_bytes(graph), bytes.size(), cudaMemcpyDeviceToHost));
    std::ofstream proof(proof_path, std::ios::binary);
    if (!proof.write(reinterpret_cast<const char*>(bytes.data()), bytes.size()))
        throw std::runtime_error("could not write CUDA proof");
    check(cudaStreamDestroy(stream));
    std::printf("Fp64 %s: 2^%u coefficients, %zu proof bytes, commit %.3f ms, opening %.3f ms\n",
        fixture.layout.onehot_k ? "one-hot" : "dense", fixture.layout.variables, bytes.size(), commit_ms, opening_ms);
}

int main(int argc, char** argv) {
    try {
        if (argc == 1) {
            synthetic_checks();
            return 0;
        }
        if (argc == 4 && !std::strcmp(argv[1], "--opening-case-info")) {
            const auto fixture = read_opening_fixture(argv[2], argv[3]);
            std::printf("parsed opening fixture: variables=%u, setup=%zu coefficients\n",
                fixture.layout.variables, fixture.matrix.size());
            return 0;
        }
        if (argc == 5 && (!std::strcmp(argv[1], "--dense-opening") || !std::strcmp(argv[1], "--onehot-opening"))) {
            const auto fixture = read_opening_fixture(argv[2], argv[3]);
            if ((fixture.layout.onehot_k != 0) != (!std::strcmp(argv[1], "--onehot-opening")))
                throw std::runtime_error("opening command and layout input types differ");
            run_opening_fixture(fixture, argv[4]);
            return 0;
        }
        if (argc == 3 && !std::strcmp(argv[1], "--opening-layout")) {
            std::ifstream file(argv[2]);
            OpeningLayout layout{};
            if (!file || !read_opening_layout(file, layout))
                throw std::runtime_error("invalid recursive opening layout");
            std::printf("parsed fp64 recursive layout: variables=%u, folds=%zu\n", layout.variables, layout.levels.size());
            for (unsigned level = 1; level < layout.levels.size(); ++level)
                std::printf("recursive commitment fold=%u split=%u\n", level,
                    unsigned(split_recursive_commitment(layout, level)));
            return 0;
        }
        if (argc == 3 && !std::strcmp(argv[1], "--oracle")) {
            run_fixture(argv[2], 0);
            return 0;
        }
        if (argc == 3 && !std::strcmp(argv[1], "--binding-oracle")) {
            check_binding(argv[2]);
            check_binding(argv[2], true);
            return 0;
        }
        const int limb_case = argc == 4 && !std::strcmp(argv[1], "--bench-fold-limbs") ? 1
                            : argc == 4 && !std::strcmp(argv[1], "--bench-limbs") ? 0 : -1;
        if (argc == 4 && (limb_case >= 0 || !std::strcmp(argv[1], "--bench-catalog"))) {
            const std::string text = argv[3];
            size_t end = 0;
            const unsigned long samples = std::stoul(text, &end);
            if (!samples || samples > 100 || end != text.size())
                throw std::runtime_error("samples must be from 1 to 100");
            run_fixture(argv[2], samples, limb_case);
            return 0;
        }
        throw std::runtime_error("usage: commitment-check [--dense-opening LAYOUT CASE PROOF | --onehot-opening LAYOUT CASE PROOF | --opening-case-info LAYOUT CASE | --opening-layout FILE | --oracle FILE | --binding-oracle FILE | --bench-catalog FILE SAMPLES | --bench-limbs FILE SAMPLES | --bench-fold-limbs FILE SAMPLES]");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}

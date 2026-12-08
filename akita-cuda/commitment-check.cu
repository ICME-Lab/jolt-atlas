#include "commitment.cuh"
#include "commitment_math.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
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
                bool outer, bool quotient, bool graph) {
    std::mt19937_64 random(0x16ba);
    constexpr unsigned positions = 2, blocks = 3, rows = 2;
    const unsigned width = positions * inner_digits.count;
    const auto host_inner = matrix(random, degree, rows, width, degree >= 256);
    Buffer<uint64_t> device_inner(host_inner);
    CommitmentSchedule schedule{{degree, rows, width, device_inner.ptr}, blocks, positions, inner_digits,
                                packed_bits, tensor};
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
    const size_t live = size_t(degree) * (positions * blocks - 1) - 2;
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

int main() {
    run(64, {22, 3}, 0, false, true, true, true);
    run(64, {1, 5}, 5, false, true, false, true);
    run(64, {3, 3}, 6, true, true, false, false);
    run(64, {1, 6}, 6, true, false, false, false);
    run(2048, {4, 16}, 0, false, false, false, false);
    std::puts("Akita CUDA commitment checks passed");
}

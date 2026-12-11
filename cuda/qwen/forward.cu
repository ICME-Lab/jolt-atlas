#include "forward.cuh"
#include "digits.cuh"

#include <algorithm>
#include <numeric>

namespace qwen_cuda {
namespace {
constexpr unsigned threads = 128;
constexpr unsigned scale = 1024;
constexpr unsigned mlp_bits = 20;

unsigned blocks(size_t n) { return unsigned(std::min<size_t>((n + threads - 1) / threads, 65535)); }

__device__ int32_t checked(int64_t value, unsigned bits, unsigned* valid) {
    const int64_t limit = int64_t{1} << (bits - 1);
    if (value >= -limit && value < limit) return int32_t(value);
    atomicAnd(valid, 0u);
    return 0;
}

__global__ void input_digits(const int32_t* x, size_t size, unsigned bits, Digits dest, unsigned* valid) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < size;
         i += size_t(gridDim.x) * blockDim.x) {
        const int32_t value = checked(x[i], bits, valid);
        emit(dest, i, uint64_t(value), valid);
    }
}

__device__ uint64_t integer_sqrt(uint64_t n) {
    uint64_t root = uint64_t(sqrt(double(n)));
    if (root && root > n / root) --root;
    if (root + 1 <= n / (root + 1)) ++root;
    return root;
}

__global__ void normalize(const int32_t* input, const int32_t* gain, int32_t* output,
                          unsigned width, unsigned bits, unsigned gain_bits,
                          uint64_t epsilon, unsigned factor, unsigned denominator,
                          unsigned norm_shift, NormDigits digits, unsigned* valid) {
    __shared__ uint64_t totals[threads / 32];
    __shared__ int64_t reciprocal;
    const unsigned row = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const size_t begin = size_t(row) * width;
    uint64_t sum = 0;
    for (unsigned col = threadIdx.x; col < width; col += threads) {
        const int64_t x = checked(input[begin + col], bits, valid);
        sum += x * x;
    }
    for (unsigned offset = 16; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (!lane) totals[warp] = sum;
    __syncthreads();
    if (!threadIdx.x) {
        sum = 0;
        for (unsigned i = 0; i < threads / 32; ++i) sum += totals[i];
        const uint64_t scaled = sum * factor;
        const uint64_t mean = scaled / denominator, rest = scaled % denominator;
        const uint64_t radicand = mean + epsilon;
        uint64_t root = integer_sqrt(radicand);
        if (!root) { atomicAnd(valid, 0u); root = 1; }
        const uint64_t low = radicand - root * root;
        const uint64_t divisor = 2 * root, rounded = (uint64_t{128} * scale << norm_shift) + root;
        const uint64_t multiplier = rounded / divisor, remainder = rounded - multiplier * divisor;
        reciprocal = int64_t(multiplier);
        const uint64_t values[]{mean, rest, denominator - 1 - rest, root, low, 2 * root - low,
                                root - 1, multiplier, remainder, divisor - 1 - remainder};
        for (unsigned i = 0; i < 10; ++i) emit(digits.rows[i], row, values[i], valid);
    }
    __syncthreads();
    for (unsigned col = threadIdx.x; col < width; col += threads) {
        const size_t i = begin + col;
        const int64_t x = checked(input[i], bits, valid);
        const int64_t divisor = int64_t{1} << (norm_shift + 10);
        const int64_t adjusted = x * reciprocal * checked(gain[col], gain_bits, valid) + divisor / 2;
        const int32_t value = checked(adjusted >> (norm_shift + 10), bits, valid);
        emit(digits.entries[0], i, uint64_t(adjusted) & (divisor - 1), valid);
        emit(digits.entries[3], i, uint64_t(value), valid);
        output[i] = value;
    }
}

__global__ void rotate(const int32_t* input, int32_t* output, const int32_t* sine, const int32_t* cosine,
                       size_t count, unsigned heads, unsigned width, unsigned bits, unsigned shift,
                       RotaryDigits digits, unsigned* valid) {
    const unsigned half = width / 2;
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count;
         i += size_t(gridDim.x) * blockDim.x) {
        const unsigned d = i % width;
        const size_t pair = i / width * width + (d + half) % width;
        const size_t angle = i / width / heads * half + d % half;
        const int64_t c = cosine[angle], s = sine[angle];
        const int64_t rotation_scale = int64_t{1} << shift;
        if (c < -rotation_scale || c > rotation_scale || s < -rotation_scale || s > rotation_scale) {
            atomicAnd(valid, 0u);
            output[i] = 0;
            continue;
        }
        const int64_t a = input[i] * c + input[pair] * (d < half ? -s : s) + rotation_scale / 2;
        const int32_t q = checked(a >> shift, bits, valid);
        output[i] = q;
        emit(digits.remainder, i, uint64_t(a) & (rotation_scale - 1), valid);
        emit(digits.quotient, i, uint64_t(q), valid);
    }
}

__global__ void residual(const int32_t* a, const int32_t* b, int32_t* output,
                         size_t size, unsigned bits, Digits digits, unsigned* valid) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < size;
         i += size_t(gridDim.x) * blockDim.x) {
        const int32_t value = checked(int64_t(a[i]) + b[i], bits, valid);
        output[i] = value;
        emit(digits, i, uint64_t(value), valid);
    }
}

struct SiluDigits { Digits value[6]; };

__global__ void gated(const int32_t* gate, const int32_t* up, const int32_t* table,
                      int32_t* output, size_t size, unsigned table_shift, unsigned product_shift, unsigned gated_bits,
                      SiluDigits digits, unsigned* valid) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < size;
         i += size_t(gridDim.x) * blockDim.x) {
        const int32_t silu_scale = int32_t{1} << table_shift;
        const int64_t divisor = int64_t{1} << product_shift;
        const int32_t silu_limit = 16 * silu_scale;
        const int32_t x = gate[i], address = min(silu_limit, max(-silu_limit, x)) + silu_limit;
        const int32_t lower = max(0, -silu_limit - x), upper = max(0, x - silu_limit);
        const int64_t activation = int64_t(table[address]) + upper;
        const int64_t numerator = activation * up[i] + divisor / 2;
        const int32_t q = checked(numerator >> product_shift, gated_bits, valid);
        const int64_t fields[]{lower + upper, 0, int64_t(uint64_t(numerator) & (divisor - 1)), q, activation, address};
        for (unsigned j = 0; j < 6; ++j) emit(digits.value[j], i, uint64_t(fields[j]), valid);
        output[i] = q;
    }
}

__global__ void stamp_down_projection(uint64_t* stamp) {
    uint64_t time;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(time));
    *stamp = time;
}

bool supported(ForwardShape s) {
    if (!attention_workspace_bytes(s.attention) || !s.hidden || s.hidden > 8192 ||
        !s.intermediate || s.intermediate > 8192 || !s.epsilon || !s.projection_rows ||
        s.attention.width % 2 || s.q_gain_bits < 2 || s.k_gain_bits < 2 ||
        s.q_gain_bits > s.weight_bits || s.k_gain_bits > s.weight_bits ||
        s.gated_bits < 2 || s.gated_bits > 30 ||
        (!s.compact_nonlinear && (s.gated_bits != 30 || s.mlp_q8))) return false;
    for (unsigned width : {s.hidden, s.attention.width}) {
        const uint64_t a = uint64_t{1} << (s.attention.activation_bits - 1);
        const unsigned factor = 4096 / std::gcd(width, 4096u);
        if (a * a > (UINT64_MAX - s.epsilon) / factor / width) return false;
    }
    return true;
}

} // namespace

ProjectionShape forward_projection_shape(ForwardShape s, unsigned projection) {
    if (projection >= 7) return {};
    const auto a = s.attention;
    const unsigned query = a.heads * a.width, key = a.kv_heads * a.width;
    const unsigned inputs[]{s.hidden, s.hidden, s.hidden, query, s.hidden, s.hidden, s.intermediate};
    const unsigned outputs[]{query, key, key, s.hidden, s.intermediate, s.intermediate, s.hidden};
    const unsigned input_bits = projection == 6 ? s.gated_bits : a.activation_bits;
    const bool compact_gate = projection == 4 && s.compact_nonlinear;
    const unsigned output_bits = projection == 4 || projection == 5
        ? std::min(a.activation_bits, mlp_bits) - (compact_gate ? 6 : 0) +
            (s.mlp_q8 && projection == 5 ? 10 : 0) : a.activation_bits;
    const unsigned input_limbs = projection == 6 && s.compact_nonlinear && input_bits == 24
        ? 3 : input_bits / 8 + 1;
    const unsigned shift = compact_gate ? 16 : s.mlp_q8 && projection == 5 ? 0 :
        s.mlp_q8 && projection == 6 ? 8 : 10;
    return {a.tokens, inputs[projection], outputs[projection], std::min(a.tokens, s.projection_rows),
            input_bits, input_limbs, s.weight_bits, s.weight_limbs, output_bits, shift};
}

size_t forward_workspace_bytes(ForwardShape s) {
    if (!supported(s)) return 0;
    size_t max = attention_workspace_bytes(s.attention);
    for (unsigned i = 0; i < 7; ++i) {
        const size_t bytes = projection_workspace_bytes(forward_projection_shape(s, i));
        if (!bytes) return 0;
        max = std::max(max, bytes);
    }
    const size_t temporary = size_t(s.attention.tokens) * s.attention.heads * s.attention.width * sizeof(int32_t);
    return ((temporary + 255) & ~size_t{255}) + max;
}

cublasStatus_t record_forward(cublasHandle_t handle, cudaStream_t stream, ForwardShape s, ForwardInput in,
                              ForwardTrace trace, const ForwardDigits& d, void* memory, size_t bytes, const cudaEvent_t* boundaries) {
    const size_t need = forward_workspace_bytes(s);
    if (!need || bytes < need || !handle || !memory || uintptr_t(memory) % 256 ||
        !trace.valid || !in.hidden || !in.cosine || !in.sine || !in.exponent || !in.silu ||
        !trace.attention_rows || !trace.normal || !trace.query || !trace.key || !trace.value ||
        !trace.attended || !trace.attention_output || !trace.residual || !trace.mlp_normal ||
        !trace.gate || !trace.up || !trace.gated || !trace.output) return CUBLAS_STATUS_INVALID_VALUE;
    for (const auto* gain : in.gain) if (!gain) return CUBLAS_STATUS_INVALID_VALUE;
    for (const auto* weight : in.weight) if (!weight) return CUBLAS_STATUS_INVALID_VALUE;
    const auto a = s.attention;
    const size_t temp_bytes = (size_t(a.tokens) * a.heads * a.width * sizeof(int32_t) + 255) & ~size_t{255};
    auto* temp = static_cast<int32_t*>(memory);
    auto* work = static_cast<uint8_t*>(memory) + temp_bytes;
    const size_t hidden = size_t(a.tokens) * s.hidden, mlp = size_t(a.tokens) * s.intermediate;
    const auto norm = [&](unsigned i, const int32_t* x, int32_t* y, unsigned rows, unsigned width,
                          unsigned gain_bits) {
        const unsigned common = std::gcd(width, 4096u);
        normalize<<<rows, threads, 0, stream>>>(x, in.gain[i], y, width, a.activation_bits, gain_bits,
            s.epsilon, 4096 / common, width / common, s.compact_nonlinear ? 14 : 16, d.normal[i], trace.valid);
    };
    const auto project = [&](unsigned i, const int32_t* x, int32_t* y, const int32_t* skip, bool pack) {
        return record_projection(handle, stream, forward_projection_shape(s, i), x, in.weight[i],
            {y, skip, d.projection[i].remainder, d.projection[i].quotient, trace.valid},
            work, bytes - temp_bytes, pack);
    };
    const auto mark = [&](ForwardBoundary boundary) {
        return !boundaries || cudaEventRecord(boundaries[boundary], stream) == cudaSuccess;
    };
    if (d.input.bits)
        input_digits<<<blocks(hidden), threads, 0, stream>>>(in.hidden, hidden, a.activation_bits, d.input, trace.valid);
    norm(0, in.hidden, trace.normal, a.tokens, s.hidden, s.weight_bits);
    if (!mark(input_normalization)) return CUBLAS_STATUS_EXECUTION_FAILED;
    auto* raw_query = trace.raw_query ? trace.raw_query : trace.query;
    auto* raw_key = trace.raw_key ? trace.raw_key : trace.key;
    auto status = project(0, trace.normal, raw_query, nullptr, true);
    if (status == CUBLAS_STATUS_SUCCESS) status = project(1, trace.normal, raw_key, nullptr, false);
    if (status == CUBLAS_STATUS_SUCCESS) status = project(2, trace.normal, trace.value, nullptr, false);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    if (!mark(qkv_projection)) return CUBLAS_STATUS_EXECUTION_FAILED;
    for (unsigned i = 0; i < 2; ++i) {
        const unsigned heads = i ? a.kv_heads : a.heads;
        const auto x = i ? trace.key : trace.query;
        const size_t size = size_t(a.tokens) * heads * a.width;
        norm(i + 1, i ? raw_key : raw_query, temp, a.tokens * heads, a.width,
             i ? s.k_gain_bits : s.q_gain_bits);
        rotate<<<blocks(size), threads, 0, stream>>>(temp, x, in.sine, in.cosine, size, heads,
            a.width, a.activation_bits, s.compact_nonlinear ? 4 : 10, d.rotary[i], trace.valid);
    }
    if (!mark(qk_rotation)) return CUBLAS_STATUS_EXECUTION_FAILED;
    status = record_attention(handle, stream, a,
        {trace.query, trace.key, trace.value, in.exponent},
        {trace.attended, trace.attention_rows, trace.valid, trace.attention_scores,
         trace.attention_maximum, trace.attention_winner}, work, bytes - temp_bytes);
    if (status == CUBLAS_STATUS_SUCCESS && !mark(attention_value)) return CUBLAS_STATUS_EXECUTION_FAILED;
    if (status == CUBLAS_STATUS_SUCCESS) status = project(3, trace.attended, trace.attention_output, nullptr, true);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    residual<<<blocks(hidden), threads, 0, stream>>>(in.hidden, trace.attention_output, trace.residual,
        hidden, a.activation_bits, d.residual, trace.valid);
    norm(3, trace.residual, trace.mlp_normal, a.tokens, s.hidden, s.weight_bits);
    if (!mark(attention_residual)) return CUBLAS_STATUS_EXECUTION_FAILED;
    status = project(4, trace.mlp_normal, trace.gate, nullptr, true);
    if (status == CUBLAS_STATUS_SUCCESS) status = project(5, trace.mlp_normal, trace.up, nullptr, false);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    if (!mark(mlp_gate_up)) return CUBLAS_STATUS_EXECUTION_FAILED;
    SiluDigits silicon{};
    std::copy_n(d.silu, 6, silicon.value);
    gated<<<blocks(mlp), threads, 0, stream>>>(trace.gate, trace.up, in.silu, trace.gated, mlp,
        s.compact_nonlinear ? 4 : 10, s.mlp_q8 ? 16 : s.compact_nonlinear ? 4 : 10,
        s.gated_bits, silicon, trace.valid);
    if (!mark(mlp_silu)) return CUBLAS_STATUS_EXECUTION_FAILED;
    if (trace.down_projection_stamps)
        stamp_down_projection<<<1, 1, 0, stream>>>(trace.down_projection_stamps);
    status = project(6, trace.gated, trace.output, trace.residual, true);
    if (status == CUBLAS_STATUS_SUCCESS && trace.down_projection_stamps)
        stamp_down_projection<<<1, 1, 0, stream>>>(trace.down_projection_stamps + 1);
    if (status == CUBLAS_STATUS_SUCCESS && !mark(down_projection)) return CUBLAS_STATUS_EXECUTION_FAILED;
    return status;
}

} // namespace qwen_cuda

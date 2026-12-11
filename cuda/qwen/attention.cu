#include "projection.cuh"
#include "digits.cuh"

#include <algorithm>

namespace qwen_cuda {
namespace {

constexpr unsigned threads = 128;
constexpr unsigned exp_limit = 4096;

unsigned pitch(unsigned size) { return (size + 31u) & ~31u; }

struct Arena {
    uint8_t* base;
    size_t bytes{};

    template<class T> T* take(size_t count) {
        bytes = (bytes + 255) & ~size_t{255};
        T* value = base ? reinterpret_cast<T*>(base + bytes) : nullptr;
        bytes += sizeof(T) * count;
        return value;
    }
};

struct Buffers {
    int8_t *q, *k, *v, *weights;
    int32_t* band;
    int64_t *accumulator, *denominator;
};

bool supported(AttentionShape s) {
    return s.tokens && s.tokens <= 65535 && s.heads && s.heads <= 128 &&
        s.kv_heads && s.heads % s.kv_heads == 0 && s.width && s.width <= 1024 &&
        s.tile_rows && s.tile_rows <= s.tokens && s.tile_rows <= 1024 &&
        s.activation_bits >= 12 && s.activation_bits <= 24 &&
        (s.limbs == 3 || s.limbs == 4) && s.exponent_shift <= 32 &&
        s.exponent_entries > 1 && s.exponent_entries <= 65536 &&
        (s.exponent_limbs == 1 || s.exponent_limbs == 2);
}

Buffers buffers(Arena& a, AttentionShape s) {
    const size_t q = size_t(s.heads) * s.tokens * pitch(s.width);
    const size_t k = size_t(s.kv_heads) * pitch(s.tokens) * pitch(s.width);
    const size_t v = size_t(s.kv_heads) * pitch(s.width) * pitch(s.tokens);
    const size_t tile = size_t(s.tile_rows) * std::max(pitch(s.tokens), pitch(s.width));
    return {a.take<int8_t>(q * s.limbs), a.take<int8_t>(k * s.limbs),
            a.take<int8_t>(v * s.limbs), a.take<int8_t>(s.exponent_limbs * size_t(s.tile_rows) * pitch(s.tokens)),
            a.take<int32_t>(tile), a.take<int64_t>(tile), a.take<int64_t>(s.tile_rows)};
}

__device__ int32_t split_digit(int32_t& value) {
    const int32_t digit = static_cast<int8_t>(value);
    value = (value - digit) / 256;
    return digit;
}

__global__ void pack_vectors(const int32_t* in, int8_t* out, unsigned tokens, unsigned heads,
                             unsigned width, unsigned stride, unsigned padded_tokens, unsigned limbs,
                             unsigned bits, unsigned* valid) {
    const size_t count = size_t(padded_tokens) * heads * stride;
    const int32_t limit = int32_t{1} << (bits - 1);
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count;
         i += size_t(gridDim.x) * blockDim.x) {
        const unsigned channel = i % stride, token = i / stride % padded_tokens, head = i / stride / padded_tokens;
        int32_t value = channel < width && token < tokens ? in[(size_t(token) * heads + head) * width + channel] : 0;
        if (value < -limit || value >= limit) {
            atomicAnd(valid, 0u);
            value = 0;
        }
        for (unsigned d = 0; d < limbs; ++d) out[i + d * count] = split_digit(value);
        if (value) atomicAnd(valid, 0u);
    }
}

__global__ void pack_values(const int32_t* in, int8_t* out, unsigned tokens, unsigned heads,
                            unsigned width, unsigned stride, unsigned padded_width, unsigned limbs,
                            unsigned bits, unsigned* valid) {
    // A warp reads contiguous channels and writes contiguous tokens.
    __shared__ int32_t tile[32][33];
    const unsigned head = blockIdx.z;
    const unsigned c0 = 32 * blockIdx.x, t0 = 32 * blockIdx.y;
    const unsigned x = threadIdx.x, y = threadIdx.y;
    const int32_t limit = int32_t{1} << (bits - 1);
    for (unsigned j = y; j < 32; j += blockDim.y) {
        const unsigned c = c0 + x, t = t0 + j;
        int32_t v = t < tokens && c < width ? in[(size_t(t) * heads + head) * width + c] : 0;
        if (v < -limit || v >= limit) {
            atomicAnd(valid, 0u);
            v = 0;
        }
        tile[j][x] = v;
    }
    __syncthreads();
    for (unsigned j = y; j < 32; j += blockDim.y) {
        const unsigned c = c0 + j, t = t0 + x;
        int32_t value = tile[x][j];
        for (unsigned d = 0; d < limbs; ++d)
            out[((size_t(d) * heads + head) * padded_width + c) * stride + t] = split_digit(value);
        if (value) atomicAnd(valid, 0u);
    }
}

__global__ void combine(const int32_t* band, int64_t* accumulator, size_t count, bool first) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count;
         i += size_t(gridDim.x) * blockDim.x)
        accumulator[i] = first ? band[i] : 256 * accumulator[i] + band[i];
}


struct Winner { int64_t score; unsigned key; };

__device__ Winner maximum(Winner a, Winner b) {
    return (b.score > a.score || (b.score == a.score && b.key > a.key)) ? b : a;
}

__global__ void exponent(AttentionShape s, AttentionInput in, AttentionOutput out, Buffers b,
                         AttentionWindow window, unsigned head, unsigned first, unsigned rows, unsigned columns) {
    __shared__ Winner maxima[threads / 32];
    __shared__ int64_t totals[threads / 32];
    const unsigned local = blockIdx.x, row = first + local, lane = threadIdx.x;
    const auto& dest = out.rows[size_t(head) * s.tokens + row];
    const int64_t* scores = b.accumulator + size_t(local) * columns;
    const size_t plane = size_t(rows) * columns, start = size_t(local) * columns;
    const size_t score_start = window.offset + window.pairs(row);
    Winner hi{INT64_MIN, 0};
    for (unsigned rank = lane; rank < window.live(row); rank += threads) {
        const auto key = window.key(row, rank);
        hi = maximum(hi, {scores[key], rank});
        if (out.retained_scores)
            out.retained_scores[score_start + rank] = scores[key];
    }
    const auto warp_max = [](Winner v) {
        for (unsigned offset = 16; offset; offset /= 2) {
            const Winner x{__shfl_xor_sync(0xffffffffu, v.score, offset),
                           __shfl_xor_sync(0xffffffffu, v.key, offset)};
            v = maximum(v, x);
        }
        return v;
    };
    hi = warp_max(hi);
    if (!(lane % 32)) maxima[lane / 32] = hi;
    __syncthreads();
    if (lane < 32) {
        hi = warp_max(lane < threads / 32 ? maxima[lane] : Winner{INT64_MIN, 0});
        if (!lane) maxima[0] = hi;
    }
    __syncthreads();
    hi = maxima[0];
    if (!lane) {
        const size_t slot = size_t(head) * s.tokens + row;
        if (out.retained_maximum) out.retained_maximum[slot] = hi.score;
        if (out.retained_winner) out.retained_winner[slot] = hi.key;
    }
    if (lane < 16 && dest.winner[lane]) *dest.winner[lane] = (hi.key >> lane) & 1;
    int64_t sum = 0;
    const unsigned limit = s.exponent_limbs == 1 ? 127 : exp_limit;
    const uint64_t mask = (uint64_t{1} << s.exponent_shift) - 1;
    for (unsigned key = lane; key < columns; key += threads) {
        int32_t weight = 0;
        const unsigned rank = window.rank(row, key);
        if (rank != unsigned(-1)) {
            const uint64_t gap = uint64_t(hi.score - scores[key]);
            const uint64_t high = gap >> s.exponent_shift;
            const uint64_t address = min(high, uint64_t(s.exponent_entries - 1));
            weight = in.exponent[address];
            if (weight < 0 || unsigned(weight) > limit) {
                atomicAnd(out.valid, 0u);
                weight = 0;
            }
            sum += weight;
            emit(dest.gap_low, rank, gap & mask, out.valid);
            if (!s.quotient_lookup) {
                if (!dest.gap_excess.bits && high != address) atomicAnd(out.valid, 0u);
                emit(dest.gap_excess, rank, high - address, out.valid);
            }
            emit(dest.address, rank, s.quotient_lookup ? high : address, out.valid);
        }
        b.weights[start + key] = split_digit(weight);
        if (s.exponent_limbs == 2) b.weights[plane + start + key] = split_digit(weight);
    }
    for (unsigned offset = 16; offset; offset /= 2) sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (!(lane % 32)) totals[lane / 32] = sum;
    __syncthreads();
    if (!lane) {
        sum = 0;
        for (unsigned i = 0; i < threads / 32; ++i) sum += totals[i];
        if (!sum) atomicAnd(out.valid, 0u);
        b.denominator[local] = sum ? sum : 1;
        emit(dest.denominator, 0, b.denominator[local] - 1, out.valid);
    }
}

__global__ void divide(AttentionShape s, AttentionOutput out, Buffers b, unsigned head,
                       unsigned first, unsigned rows, unsigned stride) {
    const size_t count = size_t(rows) * s.width;
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count;
         i += size_t(gridDim.x) * blockDim.x) {
        const unsigned local = i / s.width, channel = i % s.width, row = first + local;
        const auto& dest = out.rows[size_t(head) * s.tokens + row];
        const int64_t z = b.denominator[local], divisor = 2 * z;
        const int64_t numerator = 2 * b.accumulator[size_t(local) * stride + channel] + z;
        int64_t q = numerator / divisor, r = numerator % divisor;
        if (r < 0) { --q; r += divisor; }
        const int32_t limit = int32_t{1} << (s.activation_bits - 1);
        if (q < -limit || q >= limit) {
            atomicAnd(out.valid, 0u);
            q = 0;
        }
        out.value[(size_t(row) * s.heads + head) * s.width + channel] = int32_t(q);
        emit(dest.quotient, channel, uint64_t(q), out.valid);
        emit(dest.remainder, channel, r, out.valid);
        emit(dest.remainder_limit, channel, divisor - 1 - r, out.valid);
    }
}

unsigned blocks(size_t count) {
    return unsigned(std::min<size_t>((count + threads - 1) / threads, 65535));
}

cublasStatus_t dot(cublasHandle_t handle, cudaStream_t stream, const int8_t* left, const int8_t* right,
                   unsigned ld_left, unsigned ld_right, size_t left_plane, size_t right_plane,
                   unsigned left_limbs, unsigned right_limbs, unsigned m, unsigned n, unsigned k,
                   Buffers b) {
    const int32_t one = 1, zero = 0;
    const int top = int(left_limbs + right_limbs) - 2;
    for (int power = top; power >= 0; --power) {
        const int32_t* beta = &zero;
        for (unsigned i = 0; i < left_limbs; ++i) {
            const int j = power - int(i);
            if (j < 0 || unsigned(j) >= right_limbs) continue;
            const auto status = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k,
                &one, left + size_t(i) * left_plane, CUDA_R_8I, ld_left,
                right + size_t(j) * right_plane, CUDA_R_8I, ld_right, beta,
                b.band, CUDA_R_32I, m, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
            if (status != CUBLAS_STATUS_SUCCESS) return status;
            beta = &one;
        }
        const size_t count = size_t(m) * n;
        combine<<<blocks(count), threads, 0, stream>>>(b.band, b.accumulator, count, power == top);
    }
    return cudaPeekAtLastError() == cudaSuccess ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
}

bool supported(ProjectionShape s) {
    return s.rows && s.rows <= 65535 && s.tile_rows && s.tile_rows <= s.rows &&
        s.input && s.input <= 8192 && s.output && s.output <= 8192 &&
        s.input_bits >= 2 && s.input_bits <= 30 && s.weight_bits >= 2 && s.weight_bits <= 24 &&
        s.output_bits >= 2 && s.output_bits <= 30 && s.weight_limbs && s.weight_limbs <= 4 &&
        s.input_limbs && s.input_limbs <= 4 && s.shift <= 16 &&
        (uint64_t{1} << (s.input_bits + s.weight_bits - 2)) <= (INT64_MAX - ((int64_t{1} << s.shift) / 2)) / s.input;
}

Buffers projection_buffers(Arena& a, ProjectionShape s) {
    const size_t packed_input = size_t(s.rows) * pitch(s.input) * s.input_limbs;
    const size_t tile = size_t(s.tile_rows) * pitch(s.output);
    return {a.take<int8_t>(packed_input), nullptr, nullptr, nullptr,
            a.take<int32_t>(tile), a.take<int64_t>(tile), nullptr};
}

__global__ void project_output(ProjectionShape s, ProjectionOutput out, const int64_t* integer,
                               unsigned first, unsigned count, unsigned stride) {
    const size_t n = size_t(count) * s.output;
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n;
         i += size_t(gridDim.x) * blockDim.x) {
        const size_t pos = size_t(first) * s.output + i;
        const int64_t scale = int64_t{1} << s.shift;
        const int64_t a = integer[i / s.output * stride + i % s.output] + scale / 2;
        const int64_t quotient = a >> s.shift;
        const int64_t value = quotient + (out.residual ? out.residual[pos] : 0);
        const int64_t limit = int64_t{1} << (s.output_bits - 1);
        if (value < -limit || value >= limit) atomicAnd(out.valid, 0u);
        out.values[pos] = value >= -limit && value < limit ? static_cast<int32_t>(value) : 0;
        emit(out.remainder, pos, uint64_t(a) & (scale - 1), out.valid);
        emit(out.quotient, pos, uint64_t(value), out.valid);
    }
}

} // namespace

size_t attention_workspace_bytes(AttentionShape s) {
    if (!supported(s)) return 0;
    Arena memory{nullptr};
    buffers(memory, s);
    return memory.bytes;
}

cublasStatus_t record_attention(cublasHandle_t handle, cudaStream_t stream, AttentionShape s,
                               AttentionInput input, AttentionOutput output, void* workspace,
                               size_t bytes) {
    const size_t need = attention_workspace_bytes(s);
    if (!handle || !need || bytes < need || !workspace || uintptr_t(workspace) % 256 ||
        !input.query || !input.key || !input.value || !input.exponent ||
        !output.value || !output.rows || !output.valid) return CUBLAS_STATUS_INVALID_VALUE;
    Arena memory{static_cast<uint8_t*>(workspace)};
    const auto b = buffers(memory, s);
    const unsigned width = pitch(s.width), tokens = pitch(s.tokens);
    const size_t q_plane = size_t(s.heads) * s.tokens * width;
    const size_t k_plane = size_t(s.kv_heads) * tokens * width;
    const size_t v_plane = size_t(s.kv_heads) * width * tokens;
    pack_vectors<<<blocks(q_plane), threads, 0, stream>>>(input.query, b.q, s.tokens, s.heads,
        s.width, width, s.tokens, s.limbs, s.activation_bits, output.valid);
    pack_vectors<<<blocks(k_plane), threads, 0, stream>>>(input.key, b.k, s.tokens, s.kv_heads,
        s.width, width, tokens, s.limbs, s.activation_bits, output.valid);
    pack_values<<<dim3(width / 32, tokens / 32, s.kv_heads), dim3(32, 8), 0, stream>>>(
        input.value, b.v, s.tokens, s.kv_heads, s.width, tokens, width, s.limbs, s.activation_bits, output.valid);
    size_t offset = 0;
    for (unsigned head = 0; head < s.heads; ++head) {
        const AttentionWindow window{s.windows ? s.windows[head] : 0, offset};
        offset += window.pairs(s.tokens);
        const unsigned kv = head / (s.heads / s.kv_heads);
        for (unsigned first = 0; first < s.tokens; first += s.tile_rows) {
            const unsigned rows = std::min(s.tile_rows, s.tokens - first);
            const unsigned live_keys = first + rows, columns = pitch(live_keys);
            auto result = dot(handle, stream, b.k + size_t(kv) * tokens * width,
                b.q + (size_t(head) * s.tokens + first) * width, width, width,
                k_plane, q_plane, s.limbs, s.limbs, columns, rows, width, b);
            if (result != CUBLAS_STATUS_SUCCESS) return result;
            exponent<<<rows, threads, 0, stream>>>(s, input, output, b, window, head, first, rows, columns);
            result = dot(handle, stream, b.v + size_t(kv) * width * tokens, b.weights,
                tokens, columns, v_plane, size_t(rows) * columns, s.limbs, s.exponent_limbs,
                width, rows, columns, b);
            if (result != CUBLAS_STATUS_SUCCESS) return result;
            divide<<<blocks(size_t(rows) * s.width), threads, 0, stream>>>(s, output, b, head, first, rows, width);
        }
    }
    return cudaPeekAtLastError() == cudaSuccess ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
}

size_t projection_weight_bytes(ProjectionShape s) {
    return supported(s) ? size_t(pitch(s.input)) * pitch(s.output) * s.weight_limbs : 0;
}

size_t projection_workspace_bytes(ProjectionShape s) {
    if (!supported(s)) return 0;
    Arena a{nullptr};
    projection_buffers(a, s);
    return a.bytes;
}

cudaError_t record_projection_weights(ProjectionShape s, const int32_t* weights, int8_t* packed,
                                      unsigned* valid, cudaStream_t stream) {
    const auto bytes = projection_weight_bytes(s);
    if (!bytes || !weights || !packed || !valid) return cudaErrorInvalidValue;
    pack_vectors<<<blocks(bytes / s.weight_limbs), threads, 0, stream>>>(weights, packed,
        s.output, 1, s.input, pitch(s.input), pitch(s.output), s.weight_limbs, s.weight_bits, valid);
    return cudaPeekAtLastError();
}

cublasStatus_t record_projection(cublasHandle_t handle, cudaStream_t stream, ProjectionShape s,
                                const int32_t* input, const int8_t* packed, ProjectionOutput out,
                                void* workspace, size_t bytes, bool pack_input) {
    const auto need = projection_workspace_bytes(s);
    if (!need || bytes < need || !handle || !packed || !out.valid || !out.values ||
        !workspace || uintptr_t(workspace) % 256 || (pack_input && !input)) return CUBLAS_STATUS_INVALID_VALUE;
    Arena a{static_cast<uint8_t*>(workspace)};
    const auto b = projection_buffers(a, s);
    const unsigned width = pitch(s.input), stride = pitch(s.output);
    const size_t input_plane = size_t(s.rows) * width, weight_plane = size_t(stride) * width;
    if (pack_input) pack_vectors<<<blocks(input_plane), threads, 0, stream>>>(input, b.q,
        s.rows, 1, s.input, width, s.rows, s.input_limbs, s.input_bits, out.valid);
    for (unsigned first = 0; first < s.rows; first += s.tile_rows) {
        const unsigned take = std::min(s.tile_rows, s.rows - first);
        const auto status = dot(handle, stream, packed, b.q + size_t(first) * width, width, width,
            weight_plane, input_plane, s.weight_limbs, s.input_limbs, stride, take, width, b);
        if (status != CUBLAS_STATUS_SUCCESS) return status;
        project_output<<<blocks(size_t(take) * s.output), threads, 0, stream>>>(s, out, b.accumulator,
            first, take, stride);
    }
    return cudaPeekAtLastError() == cudaSuccess ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
}

} // namespace qwen_cuda

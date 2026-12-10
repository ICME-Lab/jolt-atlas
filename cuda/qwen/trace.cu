#include "trace.cuh"

#include <cublas_v2.h>

#include <algorithm>
#include <limits>
#include <new>
#include <vector>

namespace qwen_cuda {
namespace {

constexpr unsigned threads = 128;
constexpr int64_t scale = 1024;
constexpr int64_t silu_limit = 16 * scale;

struct Digits {
    size_t base[4]{};
    unsigned stride[4]{};
    unsigned bits{};
    bool centered{};
};

struct Fields {
    Digits field[7]{};
};

struct Writer {
    uint8_t* keys[4];
    unsigned* valid;

    __device__ void write(Digits digit, size_t row, int64_t value) const {
        if (!digit.bits) return;
        const int64_t bias = digit.centered ? (int64_t{1} << (digit.bits - 1)) : 0;
        const uint64_t encoded = uint64_t(value) + uint64_t(bias);
        if (encoded >= (uint64_t{1} << digit.bits)) atomicAnd(valid, 0);
        for (unsigned shift = 0; shift < digit.bits; shift += 4) {
            const unsigned width = min(4u, digit.bits - shift);
            keys[width - 1][digit.base[width - 1] + row * digit.stride[width - 1] + (width == 4 ? shift / 4 : 0)] =
                uint8_t((encoded >> shift) & ((1u << width) - 1));
        }
    }
};

unsigned bits_of(uint64_t n) {
    return n ? 64u - unsigned(__builtin_clzll(n)) : 0;
}

unsigned chunks(unsigned entries) { return (bits_of(entries - 1) + 3) / 4; }

template<size_t N>
Fields reserve(TraceSizes& size, size_t rows, const std::array<unsigned, N>& bits,
               unsigned signed_fields = 0) {
    std::array<unsigned, 4> stride{};
    for (unsigned n : bits) {
        stride[3] += n / 4;
        if (n % 4) ++stride[(n % 4) - 1];
    }
    auto offset = size.range_digits;
    Fields result;
    for (unsigned i = 0; i < N; ++i) {
        auto& d = result.field[i];
        d.bits = bits[i];
        d.centered = (signed_fields >> i) & 1;
        for (unsigned j = 0; j < 4; ++j) {
            d.base[j] = offset[j];
            d.stride[j] = stride[j];
        }
        offset[3] += bits[i] / 4;
        if (bits[i] % 4) ++offset[(bits[i] % 4) - 1];
    }
    for (unsigned i = 0; i < 4; ++i) size.range_digits[i] += rows * stride[i];
    return result;
}

struct Norm {
    Fields rows, values;
    unsigned factor, divisor;
};

Norm norm_layout(TraceSizes& sizes, size_t rows, unsigned width, unsigned bits) {
    const unsigned gcd = 1u << std::min(12u, unsigned(__builtin_ctz(width)));
    const unsigned divisor = width / gcd;
    const unsigned remainder = bits_of(divisor - 1);
    const unsigned slack = (divisor & (divisor - 1)) ? remainder : 0;
    const unsigned root = bits + 6;
    return {reserve(sizes, rows, std::array{2 * bits + 11, remainder, slack, root, root + 1, root + 1, root}),
            reserve(sizes, rows * width, std::array{root + 1, root + 1, bits, 10u, bits}, 20),
            4096 / gcd, divisor};
}

struct Attention {
    size_t winners;
    Fields gaps, denominator;
};

struct Layout {
    TraceSizes sizes;
    Norm norms[4]{};
    Fields projection[7]{}, rotary[2]{}, input, skip, gate, division;
    std::vector<Attention> attention;
    size_t exponent_base{}, silu_base{}, pairs{};
};

bool admitted(TraceShape s) {
    if (!s.tokens || !s.hidden || !s.heads || !s.kv_heads || s.heads % s.kv_heads ||
        !s.head_width || s.head_width % 2 || !s.intermediate || !s.epsilon ||
        s.activation_bits < 12 || s.activation_bits > 24 || s.weight_bits < 2 ||
        s.weight_bits > 24 || s.q_gain_bits < 2 || s.q_gain_bits > s.weight_bits ||
        s.k_gain_bits < 2 || s.k_gain_bits > s.weight_bits || s.exponent_shift > 32 ||
        s.score_gap_bits >= 63 || !s.exponent_max || s.exponent_max > 4096 || s.exponent_entries < 2 || s.exponent_entries >= 65536 ||
        s.tokens > 65535 || s.hidden > 65536 || s.head_width > 65536 || s.intermediate > 65536 ||
        size_t(s.heads) * s.head_width > 65536) return false;
    const auto a = static_cast<unsigned __int128>(1) << (s.activation_bits - 1);
    const auto w = static_cast<unsigned __int128>(1) << (s.weight_bits - 1);
    constexpr uint64_t margin = (UINT64_MAX - 58) / 8;
    for (unsigned width : {s.hidden, s.head_width}) {
        const unsigned gcd = 1u << std::min(12u, unsigned(__builtin_ctz(width)));
        if ((4096 / gcd) * a * a * width >= margin ||
            2 * 4096 * a * a * (width / gcd) + width >= margin ||
            4096 * a * a + s.epsilon >= margin) return false;
    }
    return ((static_cast<unsigned __int128>(1) << 29) * w * s.intermediate + 2 * a * scale + scale < margin) &&
        (4 * a * a * s.head_width < margin) &&
        (a * w * std::max({s.hidden, s.intermediate, s.heads * s.head_width}) < margin) &&
        (a * 4096 * s.tokens * 4 < margin);
}

cudaError_t layout_for(TraceShape s, bool check_silu_activation, Layout& l) {
    if (!admitted(s)) return cudaErrorInvalidValue;
    const size_t t = s.tokens, h = s.hidden, q = s.heads * s.head_width, k = s.kv_heads * s.head_width;
    const size_t m = s.intermediate;
    const unsigned bits = s.activation_bits, mlp = std::min(bits, 20u);
    auto& n = l.sizes;
    n.weights = (2 * q + 2 * k + 3 * m) * h + 2 * (h + s.head_width);
    l.input = reserve(n, t * h, std::array{bits}, 1);
    l.norms[0] = norm_layout(n, t, h, bits);
    l.projection[0] = reserve(n, t * q, std::array{10u, bits}, 2);
    l.projection[1] = reserve(n, t * k, std::array{10u, bits}, 2);
    l.projection[2] = reserve(n, t * k, std::array{10u, bits}, 2);
    l.norms[1] = norm_layout(n, t * s.heads, s.head_width, bits);
    l.rotary[0] = reserve(n, t * q, std::array{10u, bits}, 2);
    l.norms[2] = norm_layout(n, t * s.kv_heads, s.head_width, bits);
    l.rotary[1] = reserve(n, t * k, std::array{10u, bits}, 2);

    l.pairs = t * (t + 1) / 2;
    const unsigned den = bits_of(t * s.exponent_max);
    l.attention.resize(s.heads);
    for (auto& head : l.attention) {
        head.winners = n.range_digits[0];
        for (unsigned row = 0; row < t; ++row)
            n.range_digits[0] += bits_of(row) + size_t(row + 1) *
                (unsigned(s.exponent_shift % 4 == 1) + unsigned(s.score_gap_bits > s.exponent_shift &&
                    (s.score_gap_bits - s.exponent_shift) % 4 == 1));
        const std::array gaps{s.exponent_shift, s.score_gap_bits > s.exponent_shift
            ? s.score_gap_bits - s.exponent_shift : 0};
        // Width-one digits are interleaved with the variable-length winner in
        // each row. Other widths can be addressed by the triangular index.
        const size_t end = n.range_digits[0];
        n.range_digits[0] = 0;
        head.gaps = reserve(n, l.pairs, gaps);
        n.range_digits[0] = end;
        head.denominator = reserve(n, t, std::array{den});
    }
    const unsigned rem = bits_of(2 * t * s.exponent_max - 1);
    l.division = reserve(n, t * q, std::array{bits, rem, rem}, 1);
    l.projection[3] = reserve(n, t * h, std::array{10u, bits}, 2);
    l.skip = reserve(n, t * h, std::array{bits}, 1);
    l.norms[3] = norm_layout(n, t, h, bits);
    l.projection[4] = reserve(n, t * m, std::array{10u, mlp}, 2);
    l.projection[5] = reserve(n, t * m, std::array{10u, mlp}, 2);
    l.gate = reserve(n, t * m, std::array{mlp, mlp, 10u, 30u, check_silu_activation ? mlp : 0}, 24);
    l.projection[6] = reserve(n, t * h, std::array{10u, bits}, 2);
    for (size_t count : n.range_digits) l.exponent_base += count;
    l.silu_base = l.exponent_base + size_t(s.heads) * l.pairs * chunks(s.exponent_entries);
    n.selectors = l.silu_base + 4 * t * m;
    return cudaSuccess;
}

__device__ int64_t divide(int64_t a, int64_t b) {
    const int64_t q = a / b;
    return q - (a % b < 0);
}

__device__ int32_t bounded(int64_t v, unsigned bits, Writer out) {
    const int64_t lim = int64_t{1} << (bits - 1);
    if (v >= -lim && v < lim) return int32_t(v);
    atomicAnd(out.valid, 0);
    return 0;
}

__device__ uint64_t square_root(uint64_t n) {
    uint64_t root = uint64_t(sqrt(double(n)));
    if (root * root > n) --root;
    if ((root + 1) * (root + 1) <= n) ++root;
    return root;
}

template<class T>
__device__ T warp_sum(T value) {
    for (unsigned shift = 16; shift; shift /= 2) value += __shfl_down_sync(0xffffffff, value, shift);
    return value;
}

__global__ void check_hidden(const int32_t* input, int32_t* safe, size_t count, unsigned bits,
                             Writer out, Digits digit) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        const auto x = bounded(input[i], bits, out);
        out.write(digit, i, x);
        safe[i] = x;
    }
}

__global__ void rms(const int32_t* input, const int32_t* gain, int32_t* output, unsigned width,
                    unsigned bits, unsigned gain_bits, uint64_t epsilon, Norm layout, Writer out) {
    const size_t row = blockIdx.x;
    const size_t start = row * width;
    uint64_t sum = 0;
    for (unsigned c = threadIdx.x; c < width; c += blockDim.x) {
        const int64_t v = input[start + c];
        sum += v * v;
    }
    __shared__ uint64_t parts[threads / 32], root;
    sum = warp_sum(sum);
    if (!(threadIdx.x % 32)) parts[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        sum = warp_sum(threadIdx.x < threads / 32 ? parts[threadIdx.x] : uint64_t{0});
        if (!threadIdx.x) {
            const uint64_t scaled = sum * layout.factor;
            const uint64_t mean = scaled / layout.divisor, rem = scaled % layout.divisor;
            const uint64_t radicand = mean + epsilon;
            root = square_root(radicand);
            const uint64_t low = radicand - root * root;
            const uint64_t fields[]{mean, rem, layout.divisor - 1 - rem, root, low, 2 * root - low, root - 1};
            if (!root) { atomicAnd(out.valid, 0); root = 1; }
            for (unsigned j = 0; j < 7; ++j) out.write(layout.rows.field[j], row, fields[j]);
        }
    }
    __syncthreads();
    const int64_t den = 2 * root;
    for (unsigned c = threadIdx.x; c < width; c += blockDim.x) {
        const size_t i = start + c;
        const int64_t num = 128 * scale * input[i] + int64_t(root);
        const int64_t q = divide(num, den), rem = num - q * den;
        const int64_t p = q * bounded(gain[c], gain_bits, out) + scale / 2;
        const int64_t y = p >> 10;
        const int64_t fields[]{rem, den - 1 - rem, q, p - y * scale, y};
        for (unsigned j = 0; j < 5; ++j) out.write(layout.values.field[j], i, fields[j]);
        output[i] = bounded(y, bits, out);
    }
}

__global__ void rope(const int32_t* input, int32_t* output, const int32_t* cos, const int32_t* sin,
                     size_t count, unsigned heads, unsigned width, unsigned bits, Fields d, Writer out) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        const unsigned col = i % width, half = width / 2;
        const size_t other = col < half ? i + half : i - half;
        const size_t position = i / (heads * width) * half + col % half;
        const int64_t s = max(-scale, min(scale, int64_t(sin[position])));
        const int64_t c = max(-scale, min(scale, int64_t(cos[position])));
        const int64_t v = c * input[i] + (col < half ? -s : s) * input[other] + scale / 2;
        const int64_t q = v >> 10;
        out.write(d.field[0], i, v - q * scale);
        out.write(d.field[1], i, q);
        output[i] = bounded(q, bits, out);
    }
}

__device__ size_t triangular(size_t row) { return row * (row + 1) / 2; }

__global__ void scores(const int32_t* q, const int32_t* k, int64_t* output, TraceShape s, size_t pairs) {
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned row = blockIdx.y, head = blockIdx.z;
    const unsigned kv = head / (s.heads / s.kv_heads);
    const auto* query = q + (size_t(row) * s.heads + head) * s.head_width;
    auto* dst = output + head * pairs + triangular(row);
    for (unsigned j = blockIdx.x * (threads / 32) + warp; j <= row; j += (threads / 32) * gridDim.x) {
        const auto* key = k + (size_t(j) * s.kv_heads + kv) * s.head_width;
        int64_t sum = 0;
        for (unsigned c = lane; c < s.head_width; c += 32) sum += int64_t(query[c]) * key[c];
        sum = warp_sum(sum);
        if (!lane) dst[j] = sum;
    }
}

// Sum of ceil(log2(j + 1)) for rows j < row.
__device__ size_t winner_prefix(unsigned row) {
    if (!row) return 0;
    const unsigned exact = row > 1 ? 32 - __clz(row - 1) : 0;
    return size_t(row) * exact - ((size_t{1} << exact) - 1);
}

struct Winner { int64_t score; unsigned key; };

__device__ Winner best(Winner a, Winner b) {
    return b.score > a.score || (b.score == a.score && b.key > a.key) ? b : a;
}

__global__ void exponent(const int64_t* scores, uint16_t* values, uint64_t* denominator,
                         const int32_t* table, const Attention* layouts, size_t pairs,
                         TraceShape s, size_t exponent_base, uint8_t* keys, Writer out) {
    const unsigned t = blockIdx.x, h = blockIdx.y, lane = threadIdx.x % 32;
    const auto layout = layouts[h];
    const size_t prefix = triangular(t), base = size_t(h) * pairs + prefix;
    Winner w{INT64_MIN, 0};
    for (unsigned j = threadIdx.x; j <= t; j += threads) w = best(w, {scores[base + j], j});
    for (unsigned k = 16; k; k /= 2)
        w = best(w, {__shfl_down_sync(0xffffffff, w.score, k), __shfl_down_sync(0xffffffff, w.key, k)});
    __shared__ Winner candidates[threads / 32], maximum;
    __shared__ uint64_t sums[threads / 32];
    if (!lane) candidates[threadIdx.x / 32] = w;
    __syncthreads();
    const unsigned width = t ? 32 - __clz(t) : 0;
    const unsigned narrow = layout.gaps.field[0].stride[0];
    const size_t winner = layout.winners + winner_prefix(t) + prefix * narrow;
    if (!threadIdx.x) {
        w = candidates[0];
        for (unsigned i = 1; i < threads / 32; ++i) w = best(w, candidates[i]);
        maximum = w;
        for (unsigned b = 0; b < width; ++b) out.keys[0][winner + b] = (w.key >> b) & 1;
    }
    __syncthreads();
    const unsigned chunks = (32 - __clz(s.exponent_entries - 1) + 3) / 4;
    const size_t domain = size_t(s.heads) * pairs;
    const uint64_t mask = (uint64_t{1} << s.exponent_shift) - 1;
    uint64_t sum = 0;
    for (unsigned j = threadIdx.x; j <= t; j += threads) {
        const uint64_t gap = maximum.score - scores[base + j];
        const uint64_t high = gap >> s.exponent_shift;
        const unsigned address = unsigned(min(high, uint64_t(s.exponent_entries - 1)));
        const int32_t weight = table[address];
        if (weight < 0 || unsigned(weight) > s.exponent_max) atomicAnd(out.valid, 0);
        values[base + j] = uint16_t(weight >= 0 && unsigned(weight) <= s.exponent_max ? weight : 0);
        sum += values[base + j];
        auto fields = layout.gaps;
        for (unsigned i = 0; i < 2; ++i)
            fields.field[i].base[0] += winner + width - prefix * narrow;
        out.write(fields.field[0], prefix + j, gap & mask);
        if (!fields.field[1].bits && high != address) atomicAnd(out.valid, 0);
        out.write(fields.field[1], prefix + j, high - address);
        for (unsigned b = 0; b < chunks; ++b)
            keys[exponent_base + b * domain + base + j] = (address >> (4 * b)) & 15;
    }
    sum = warp_sum(sum);
    if (!lane) sums[threadIdx.x / 32] = sum;
    __syncthreads();
    if (!threadIdx.x) {
        for (unsigned i = 1; i < threads / 32; ++i) sum += sums[i];
        if (!sum) { atomicAnd(out.valid, 0); sum = 1; }
        denominator[size_t(h) * s.tokens + t] = sum;
        out.write(layout.denominator.field[0], t, sum - 1);
    }
}

__global__ void attend(const int32_t* v, const uint16_t* exp, const uint64_t* denominator,
                       int32_t* output, TraceShape s, size_t pairs, Fields fields, Writer out) {
    // Independent warps work on chunks of the value width; four warps
    // accumulate disjoint keys and reduce the four partial numerators.
    const unsigned row = blockIdx.y, head = blockIdx.z;
    const unsigned col = 32 * blockIdx.x + threadIdx.x % 32;
    const unsigned w = threadIdx.x / 32;
    const unsigned kv = head / (s.heads / s.kv_heads);
    const auto* weights = exp + size_t(head) * pairs + triangular(row);
    int64_t sum = 0;
    if (col < s.head_width)
        for (unsigned j = w; j <= row; j += threads / 32)
            sum += int64_t(weights[j]) * v[(size_t(j) * s.kv_heads + kv) * s.head_width + col];
    __shared__ int64_t partial[threads];
    partial[threadIdx.x] = sum;
    __syncthreads();
    if (w || col >= s.head_width) return;
    for (unsigned i = 1; i < threads / 32; ++i) sum += partial[threadIdx.x + 32 * i];
    const int64_t d = denominator[size_t(head) * s.tokens + row];
    const int64_t n = 2 * sum + d;
    const int64_t q = divide(n, 2 * d);
    const int64_t rem = n - q * (2 * d);
    const size_t index = (size_t(head) * s.tokens + row) * s.head_width + col;
    out.write(fields.field[0], index, q);
    out.write(fields.field[1], index, rem);
    out.write(fields.field[2], index, 2 * d - 1 - rem);
    output[(size_t(row) * s.heads + head) * s.head_width + col] = bounded(q, s.activation_bits, out);
}

__global__ void residual(int32_t* x, const int32_t* input, size_t count, unsigned bits,
                         Digits digits, Writer out) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        x[i] = bounded(int64_t(x[i]) + input[i], bits, out);
        out.write(digits, i, x[i]);
    }
}

__global__ void gated(int32_t* gate, const int32_t* up, const int32_t* table, size_t count,
                       size_t first_key, uint8_t* keys, Fields digits, Writer out) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        const int64_t x = gate[i], u = up[i];
        const unsigned key = unsigned(max(-silu_limit, min(silu_limit, x)) + silu_limit);
        const int64_t low = max(int64_t{0}, -silu_limit - x);
        const int64_t high = max(int64_t{0}, x - silu_limit);
        const int64_t table_value = max(-int64_t{1 << 19}, min(int64_t{1 << 19}, int64_t(table[key])));
        const int64_t activation = table_value + high;
        const int64_t v = activation * u + scale / 2;
        const int64_t q = v >> 10;
        const int64_t fields[]{low, high, v - q * scale, q, activation};
        for (unsigned j = 0; j < 5; ++j) out.write(digits.field[j], i, fields[j]);
        for (unsigned j = 0; j < 4; ++j) keys[first_key + j * count + i] = (key >> (4 * j)) & 15;
        gate[i] = bounded(q, 30, out);
    }
}

// Signed base-256 digits keep all GEMMs in the int8/int32 Tensor Core path.
unsigned planes(unsigned bits) { return bits / 8 + 1; }
unsigned padded(unsigned n) { return (n + 31) & ~31u; }
unsigned blocks(size_t n) { return unsigned(std::min<size_t>((n + threads - 1) / threads, 65535)); }

__global__ void pack(const int32_t* input, int8_t* output, unsigned rows, unsigned width,
                     unsigned pitch, unsigned dim, unsigned n, unsigned bits, Writer out) {
    const size_t count = size_t(pitch) * dim;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        const unsigned row = i / pitch, column = i % pitch;
        int32_t value = row < rows && column < width ? bounded(input[size_t(row) * width + column], bits, out) : 0;
        for (unsigned digit = 0; digit < n; ++digit) {
            const auto low = int8_t(value);
            output[digit * count + i] = low;
            value = (value - low) >> 8;
        }
    }
}

__global__ void combine(const int32_t* band, int64_t* result, size_t count, unsigned cols,
                        unsigned pitch, unsigned power, bool top) {
    const int64_t factor = int64_t{1} << (8 * power);
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        const int64_t term = band[i / cols * pitch + i % cols];
        result[i] = term * factor + (top ? 0 : result[i]);
    }
}

__global__ void quantize(const int64_t* input, const int32_t* residual, int32_t* output,
                         size_t count, unsigned bits, Fields digits, Writer out) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        const int64_t a = input[i] + scale / 2;
        const int64_t q = a >> 10;
        const int64_t y = q + (residual ? residual[i] : 0);
        out.write(digits.field[0], i, a - q * scale);
        out.write(digits.field[1], i, y);
        output[i] = bounded(y, bits, out);
    }
}

__global__ void initialize(unsigned* valid) { *valid = 1; }

__global__ void validate_tables(const int32_t* exponent, const int32_t* silu, TraceShape s,
                                bool check_silu, unsigned* valid) {
    const unsigned bits = min(s.activation_bits, 20u);
    const int32_t bound = 1 << (bits - 1);
    for (unsigned i = blockIdx.x * threads + threadIdx.x; i < 32769; i += gridDim.x * threads) {
        if (silu[i] < -bound || silu[i] >= bound) atomicAnd(valid, 0);
    }
    for (unsigned i = blockIdx.x * threads + threadIdx.x; i < s.exponent_entries; i += gridDim.x * threads) {
        if (exponent[i] < 0 || unsigned(exponent[i]) > s.exponent_max) atomicAnd(valid, 0);
    }
    if (!blockIdx.x && !threadIdx.x) {
        const int64_t excess = max(int64_t(bound - 1) - silu_limit, int64_t{0});
        if (check_silu != (int64_t(silu[32768]) + excess > bound - 1) ||
            exponent[0] <= 0 || exponent[s.exponent_entries - 1] != 0)
            atomicAnd(valid, 0);
    }
}

__global__ void validate_rotary(const int32_t* cosine, const int32_t* sine, size_t size, unsigned* valid) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < size; i += size_t(gridDim.x) * blockDim.x)
        if (cosine[i] < -scale || cosine[i] > scale || sine[i] < -scale || sine[i] > scale)
            atomicAnd(valid, 0);
}

cudaError_t status_of(cublasStatus_t status) {
    if (status == CUBLAS_STATUS_SUCCESS) return cudaSuccess;
    if (status == CUBLAS_STATUS_ALLOC_FAILED) return cudaErrorMemoryAllocation;
    if (status == CUBLAS_STATUS_INVALID_VALUE) return cudaErrorInvalidValue;
    if (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_ARCH_MISMATCH) return cudaErrorNotSupported;
    return cudaErrorUnknown;
}

} // namespace

struct TracePlan {
    cudaGraphExec_t graph{};
    cublasHandle_t blas{};
    std::vector<void*> allocations;

    template<class T>
    cudaError_t allocate(T*& pointer, size_t count) {
        if (!count || count > SIZE_MAX / sizeof(T)) return cudaErrorInvalidValue;
        auto status = cudaMalloc(&pointer, count * sizeof(T));
        if (status == cudaSuccess) allocations.push_back(pointer);
        return status;
    }

    ~TracePlan() {
        if (graph) cudaGraphExecDestroy(graph);
        if (blas) cublasDestroy(blas);
        for (auto ptr : allocations) cudaFree(ptr);
    }
};

namespace {

struct ProjectionScratch {
    int8_t *lhs{}, *rhs{};
    int32_t* band{};
    int64_t* acc{};
};

cudaError_t project(cublasHandle_t blas, ProjectionScratch tmp, TraceShape s,
                    const int32_t* x, const int32_t* w, unsigned inner, unsigned cols,
                    unsigned x_bits, unsigned out_bits, const int32_t* skip, int32_t* y,
                    Fields digits, Writer out, cudaStream_t stream, bool pack_input) {
    const unsigned m = padded(s.tokens), n = padded(cols), k = padded(inner);
    const unsigned a = planes(x_bits), b = planes(s.weight_bits);
    const size_t na = size_t(m) * k, nb = size_t(n) * k;
    const size_t count = size_t(s.tokens) * cols;
    if (uint64_t(k) * std::min(a, b) * 16384 > INT32_MAX) return cudaErrorInvalidValue;
    if (pack_input) pack<<<blocks(na), threads, 0, stream>>>(x, tmp.lhs, s.tokens, inner, k, m, a, x_bits, out);
    pack<<<blocks(nb), threads, 0, stream>>>(w, tmp.rhs, cols, inner, k, n, b, s.weight_bits, out);
    for (int power = int(a + b) - 2; power >= 0; --power) {
        const int32_t alpha = 1;
        int32_t beta = 0;
        for (unsigned i = 0; i < a; ++i) {
            const int j = power - int(i);
            if (j < 0 || unsigned(j) >= b) continue;
            const auto result = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k,
                &alpha, tmp.rhs + j * nb, CUDA_R_8I, k, tmp.lhs + i * na, CUDA_R_8I, k,
                &beta, tmp.band, CUDA_R_32I, n, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
            if (result != CUBLAS_STATUS_SUCCESS) return status_of(result);
            beta = 1;
        }
        combine<<<blocks(count), threads, 0, stream>>>(tmp.band, tmp.acc, count, cols, n,
            unsigned(power), power == int(a + b) - 2);
    }
    quantize<<<blocks(count), threads, 0, stream>>>(tmp.acc, skip, y, count, out_bits, digits, out);
    return cudaPeekAtLastError();
}

struct Arena {
    uint8_t* memory;
    size_t offset{};

    template<class T>
    T* take(size_t count) {
        offset = (offset + 255) & ~size_t{255};
        auto* result = memory ? reinterpret_cast<T*>(memory + offset) : nullptr;
        offset += count * sizeof(T);
        return result;
    }
};

constexpr size_t blas_bytes = size_t{4} << 20;

struct Scratch {
    ProjectionScratch gemm;
    uint8_t* blas;
    int32_t *current, *norm, *query, *key, *value, *attended, *gate, *up;
    int64_t* score;
    uint16_t* exp;
    uint64_t* denominator;
};

Scratch scratch_layout(TraceShape s, Arena& arena) {
    const unsigned q = s.heads * s.head_width, k = s.kv_heads * s.head_width;
    const unsigned t = s.tokens, h = s.hidden, m = s.intermediate;
    const unsigned n = padded(t);
    const unsigned widths[]{h, h, h, q, h, h, m};
    const unsigned heights[]{q, k, k, h, m, m, h};
    size_t lhs = 0, rhs = 0, band = 0, acc = 0;
    for (unsigned i = 0; i < 7; ++i) {
        const auto width = padded(widths[i]), cols = padded(heights[i]);
        lhs = std::max(lhs, size_t(n) * width * planes(i == 6 ? 30 : s.activation_bits));
        rhs = std::max(rhs, size_t(cols) * width * planes(s.weight_bits));
        band = std::max(band, size_t(n) * cols);
        acc = std::max(acc, size_t(t) * heights[i]);
    }
    const size_t scores = size_t(s.heads) * t * (size_t(t) + 1) / 2;
    return {{arena.take<int8_t>(lhs), arena.take<int8_t>(rhs), arena.take<int32_t>(band), arena.take<int64_t>(acc)},
        arena.take<uint8_t>(blas_bytes), arena.take<int32_t>(size_t(t) * h),
        arena.take<int32_t>(size_t(t) * std::max(h, q)), arena.take<int32_t>(size_t(t) * q),
        arena.take<int32_t>(size_t(t) * k), arena.take<int32_t>(size_t(t) * k),
        arena.take<int32_t>(size_t(t) * q), arena.take<int32_t>(size_t(t) * m),
        arena.take<int32_t>(size_t(t) * m), arena.take<int64_t>(scores),
        arena.take<uint16_t>(scores), arena.take<uint64_t>(size_t(s.heads) * t)};
}

cudaError_t prepare(TracePlan& plan, TraceShape s, TraceInput input, TraceOutput output,
                    const Layout& l, cudaStream_t stream, TraceWorkspace workspace) {
    const unsigned q = s.heads * s.head_width, k = s.kv_heads * s.head_width;
    const unsigned t = s.tokens, h = s.hidden, m = s.intermediate, a = s.activation_bits;
    const unsigned mlp = std::min(a, 20u);
    const size_t hidden = size_t(t) * h;
    const unsigned widths[]{h, h, h, q, h, h, m};
    const unsigned heights[]{q, k, k, h, m, m, h};
    const int32_t* weights[7]{};
    const int32_t* offset = input.weights;
    for (unsigned i = 0; i < 7; ++i) {
        weights[i] = offset;
        offset += size_t(widths[i]) * heights[i];
    }
    const auto *gain_input = offset, *gain_q = gain_input + h, *gain_k = gain_q + s.head_width;
    const auto *gain_mlp = gain_k + s.head_width;
    Writer writer{{}, output.valid};
    size_t start = 0;
    for (unsigned i = 0; i < 4; ++i) {
        writer.keys[i] = output.selectors + start;
        start += l.sizes.range_digits[i];
    }
    const auto bytes = trace_workspace_bytes(s);
    auto* memory = static_cast<uint8_t*>(workspace.buffer);
    Attention* attention{};
    cudaError_t status;
    if (memory) {
        if (workspace.bytes < bytes || uintptr_t(memory) % 256) return cudaErrorInvalidValue;
    } else {
        status = plan.allocate(memory, bytes);
        if (status != cudaSuccess) return status;
    }
    Arena arena{memory};
    const auto state = scratch_layout(s, arena);
    const auto [gemm, blas_workspace, current, norm, query, key, value,
        attended, gate, up, score, exp, denominator] = state;
    status = plan.allocate(attention, s.heads);
    if (status != cudaSuccess) return status;
    status = cudaMemcpy(attention, l.attention.data(), s.heads * sizeof(Attention), cudaMemcpyHostToDevice);
    if (status != cudaSuccess) return status;
    if ((status = status_of(cublasCreate(&plan.blas))) != cudaSuccess ||
        (status = status_of(cublasSetStream(plan.blas, stream))) != cudaSuccess ||
        (status = status_of(cublasSetWorkspace(plan.blas, blas_workspace, blas_bytes))) != cudaSuccess)
        return status;

    status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (status != cudaSuccess) return status;
    const auto normalize = [&](const int32_t* from, const int32_t* gain, int32_t* to,
                               unsigned rows, unsigned width, unsigned bits, unsigned index) {
        rms<<<rows, threads, 0, stream>>>(from, gain, to, width, a, bits, s.epsilon, l.norms[index], writer);
    };
    const auto linear = [&](unsigned i, const int32_t* from, int32_t* to, unsigned in_bits,
                             unsigned out_bits, const int32_t* skip = nullptr) {
        return project(plan.blas, state.gemm, s, from, weights[i], widths[i], heights[i],
            in_bits, out_bits, skip, to, l.projection[i], writer, stream, i != 1 && i != 2 && i != 5);
    };
    initialize<<<1, 1, 0, stream>>>(output.valid);
    status = cudaPeekAtLastError();
    if (status == cudaSuccess && output.selector_capacity != l.sizes.selectors)
        status = cudaMemsetAsync(output.selectors + l.sizes.selectors, 255,
                                 output.selector_capacity - l.sizes.selectors, stream);
    if (status == cudaSuccess) {
        const size_t rotary = size_t(t) * s.head_width / 2;
        validate_tables<<<128, threads, 0, stream>>>(input.exponent, input.silu, s, input.check_silu_activation, output.valid);
        validate_rotary<<<blocks(rotary), threads, 0, stream>>>(input.cosine, input.sine, rotary, output.valid);
        check_hidden<<<blocks(hidden), threads, 0, stream>>>(input.hidden, current, hidden, a, writer, l.input.field[0]);
        normalize(current, gain_input, norm, t, h, s.weight_bits, 0);
        status = linear(0, norm, query, a, a);
    }
    if (status == cudaSuccess) status = linear(1, norm, key, a, a);
    if (status == cudaSuccess) status = linear(2, norm, value, a, a);
    if (status == cudaSuccess) {
        normalize(query, gain_q, norm, t * s.heads, s.head_width, s.q_gain_bits, 1);
        rope<<<blocks(size_t(t) * q), threads, 0, stream>>>(norm, query, input.cosine, input.sine,
            size_t(t) * q, s.heads, s.head_width, a, l.rotary[0], writer);
        normalize(key, gain_k, norm, t * s.kv_heads, s.head_width, s.k_gain_bits, 2);
        rope<<<blocks(size_t(t) * k), threads, 0, stream>>>(norm, key, input.cosine, input.sine,
            size_t(t) * k, s.kv_heads, s.head_width, a, l.rotary[1], writer);
        scores<<<dim3((t + 31) / 32, t, s.heads), threads, 0, stream>>>(query, key, score, s, l.pairs);
        exponent<<<dim3(t, s.heads), threads, 0, stream>>>(score, exp, denominator,
            input.exponent, attention, l.pairs, s, l.exponent_base, output.selectors, writer);
        attend<<<dim3((s.head_width + 31) / 32, t, s.heads), threads, 0, stream>>>(value, exp,
            denominator, attended, s, l.pairs, l.division, writer);
        status = linear(3, attended, norm, a, a);
    }
    if (status == cudaSuccess) {
        residual<<<blocks(hidden), threads, 0, stream>>>(norm, current, hidden, a, l.skip.field[0], writer);
        normalize(norm, gain_mlp, current, t, h, s.weight_bits, 3);
        status = linear(4, current, gate, a, mlp);
    }
    if (status == cudaSuccess) status = linear(5, current, up, a, mlp);
    if (status == cudaSuccess) {
        gated<<<blocks(size_t(t) * m), threads, 0, stream>>>(gate, up, input.silu,
            size_t(t) * m, l.silu_base, output.selectors, l.gate, writer);
        status = linear(6, gate, output.hidden, 30, a, norm);
    }
    cudaGraph_t graph{};
    const auto end = cudaStreamEndCapture(stream, &graph);
    if (status == cudaSuccess) status = end;
    if (status == cudaSuccess) status = cudaGraphInstantiate(&plan.graph, graph, 0);
    if (graph) cudaGraphDestroy(graph);
    return status;
}

} // namespace

size_t trace_workspace_bytes(TraceShape shape) {
    if (!admitted(shape)) return 0;
    Arena arena{};
    scratch_layout(shape, arena);
    return arena.offset;
}

cudaError_t trace_sizes(TraceShape shape, bool check_silu_activation, TraceSizes& sizes) {
    try {
        Layout layout{};
        const auto status = layout_for(shape, check_silu_activation, layout);
        sizes = layout.sizes;
        return status;
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
}

cudaError_t prepare_trace(TracePlan** out, TraceShape shape, TraceInput input, TraceOutput output,
                          cudaStream_t stream, TraceWorkspace workspace) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    if (!stream || !input.hidden || !input.weights || !input.cosine || !input.sine ||
        !input.exponent || !input.silu || !output.hidden || !output.selectors || !output.valid)
        return cudaErrorInvalidValue;
    auto* plan = new (std::nothrow) TracePlan;
    if (!plan) return cudaErrorMemoryAllocation;
    cudaError_t status;
    try {
        plan->allocations.reserve(2);
        Layout layout{};
        status = layout_for(shape, input.check_silu_activation, layout);
        if (status == cudaSuccess)
            status = output.selector_capacity < layout.sizes.selectors ? cudaErrorInvalidValue :
                prepare(*plan, shape, input, output, layout, stream, workspace);
    } catch (const std::bad_alloc&) {
        status = cudaErrorMemoryAllocation;
    }
    if (status == cudaSuccess) *out = plan;
    else delete plan;
    return status;
}

cudaError_t launch_trace(const TracePlan* plan, cudaStream_t stream) {
    return plan ? cudaGraphLaunch(plan->graph, stream) : cudaErrorInvalidValue;
}

void free_trace(TracePlan* plan) { delete plan; }

} // namespace qwen_cuda

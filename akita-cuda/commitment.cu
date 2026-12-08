#include "commitment.cuh"
#include "commitment_math.cuh"
#include "kernel_common.cuh"

#include <algorithm>
#include <array>
#include <limits>
#include <new>
#include <type_traits>
#include <vector>

namespace akita_cuda {
namespace {

constexpr unsigned threads = 256;
constexpr unsigned frequencies = 32;
constexpr unsigned splits = 4;
constexpr unsigned rhs_tile = 2;
// Four full-size A batches use 256 MiB of inputs plus 128 KiB of products.
constexpr size_t scratch_target = 257u << 20;

unsigned grid_for(size_t count, unsigned block_size) {
    return unsigned((count + block_size - 1) / block_size);
}

struct Transform {
    unsigned degree, rows, width, primes;
    CommitCrt crt;
    const CommitTwiddle* roots;
    const uint32_t* matrix;
};

struct MatrixPlan {
    Transform shape{};
    unsigned batch_tile{};
    unsigned limbs{};
    uint32_t* transformed{};
    CommitTwiddle* roots{};
    std::vector<CommitTwiddle> host_roots;
};

struct CompressionPlan {
    MatrixPlan negacyclic;
    MatrixPlan cyclic;
    uint8_t* packed{};
    uint64_t* image{};
    uint64_t* quotient{};
    size_t input_coefficients{};
};

struct MatrixSource {
    const uint64_t* coefficients;
    __device__ uint32_t load(size_t polynomial, unsigned k, Transform t, CommitPrime p) const {
        const uint64_t x = coefficients[polynomial * t.degree + k];
        const bool negative = x > modulus / 2;
        const uint32_t magnitude = commit_reduce(negative ? modulus - x : x, p);
        return negative && magnitude ? p.value - magnitude : magnitude;
    }
};

template <unsigned Limbs>
struct SplitMatrixSource {
    const uint64_t* coefficients;
    CommitDecomposition decomposition;
    __device__ uint32_t load(size_t polynomial, unsigned k, Transform t, CommitPrime p) const {
        const unsigned row = polynomial / t.width;
        const size_t column = size_t(row / Limbs) * t.width + polynomial % t.width;
        if constexpr (Limbs == 3)
            return commit_signed_residue(commit_digit(coefficients[column * t.degree + k], row % Limbs, decomposition), p);
        const int64_t digit = commit_wide_digit(coefficients[column * t.degree + k], row % Limbs, decomposition);
        const uint64_t magnitude = digit < 0 ? uint64_t(-digit) : uint64_t(digit);
        const uint32_t residue = commit_reduce(magnitude, p);
        return digit < 0 && residue ? p.value - residue : residue;
    }
};

enum class SourceKind { Dense, Packed, Tensor, OneHot };

struct InnerSource {
    const uint64_t* coefficients;
    const uint8_t* digits;
    size_t live_digits;
    unsigned digit_bits;
    unsigned indirect_digits{};
    unsigned first_block;
    unsigned planes;
    CommitDecomposition decomposition;
};

template <SourceKind Kind>
struct InnerLoader : InnerSource {
    __device__ uint32_t load(size_t polynomial, unsigned k, Transform t, CommitPrime p) const {
        if constexpr (Kind == SourceKind::OneHot) {
            const size_t i = (size_t(first_block) * t.width + polynomial) * t.degree + k;
            return i < live_digits && digits[i / 16] == i % 16;
        } else {
            const size_t block = first_block + polynomial / t.width;
            const unsigned column = polynomial % t.width;
            const size_t ring = block * (t.width / planes) + column / planes;
            const size_t start = ring * t.degree;
            if constexpr (Kind == SourceKind::Dense) {
                const size_t i = start + k;
                const uint64_t x = i < live_digits ? coefficients[i] : 0;
                return commit_signed_residue(commit_digit(x, column % planes, decomposition), p);
            } else {
                int value;
                if constexpr (Kind == SourceKind::Tensor) value = tensor_ring_digit(*this, start, t.degree, k);
                else value = read_digit(*this, start + k);
                if (planes > 1) {
                    const uint64_t x = value < 0 ? modulus - uint64_t(-value) : uint64_t(value);
                    value = commit_digit(x, column % planes, decomposition);
                }
                return commit_signed_residue(value, p);
            }
        }
    }
};

struct OuterSource {
    const uint64_t* inner;
    const CommitmentSlice* slices;
    unsigned inner_degree, inner_rows, planes, first_slice;
    CommitDecomposition decomposition;
    __device__ uint32_t load(size_t polynomial, unsigned k, Transform t, CommitPrime p) const {
        const auto slice = slices[first_slice + polynomial / t.width];
        const size_t plane = polynomial % t.width;
        const unsigned subcolumns = inner_degree / t.degree;
        const unsigned per_block = inner_rows * subcolumns * planes;
        const unsigned block = slice.begin_block + plane / per_block;
        if (block >= slice.end_block) return 0;
        const unsigned within = plane % per_block;
        const unsigned row = within / (subcolumns * planes);
        const unsigned subcolumn = (within / planes) % subcolumns;
        const size_t index = (size_t(block) * inner_rows + row) * inner_degree + subcolumn * t.degree + k;
        return commit_signed_residue(commit_digit(inner[index], within % planes, decomposition), p);
    }
};

struct CompressionSource {
    const uint8_t* packed;
    size_t digits;
    __device__ uint32_t load(size_t polynomial, unsigned k, Transform t, CommitPrime p) const {
        const size_t i = polynomial * t.degree + k;
        return i < digits && (packed[i / 8] >> (i % 8) & 1) ? p.value - 1 : 0;
    }
};

__global__ void pack_negative_binary(const uint64_t* source, size_t count, uint8_t* destination) {
    const size_t byte = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (byte >= count * 8) return;
    unsigned word = 0;
    #pragma unroll
    for (unsigned b = 0; b < 8; ++b) {
        const size_t i = 8 * byte + b;
        const uint64_t x = source[i % count];
        const uint64_t negative = x ? modulus - x : 0;
        word |= unsigned(negative >> (i / count) & 1) << b;
    }
    destination[byte] = uint8_t(word);
}

// Shared-memory transforms use the same short, batched layout as mxx. DIF
// forward and DIT inverse share bit-reversed frequency order.
constexpr unsigned short_transforms_per_block = 4;

template <bool Short>
__device__ void sync_transform() {
    if constexpr (Short) __syncwarp();
    else __syncthreads();
}

template <bool Negacyclic, bool Short, typename Source>
__device__ void forward_head(Transform t, Source source, size_t polynomial, unsigned lane,
                             unsigned stride_threads, CommitPrime prime,
                             const CommitTwiddle* roots, uint32_t* values) {
    for (unsigned k = lane; k < t.degree; k += stride_threads) {
        const uint32_t x = source.load(polynomial, k, t, prime);
        if constexpr (Negacyclic && std::is_same_v<Source, InnerLoader<SourceKind::OneHot>>)
            values[k] = x ? roots[2 * t.degree + k].value : 0;
        else
            values[k] = Negacyclic ? commit_mul(x, roots[2 * t.degree + k], prime.value) : x;
    }
    sync_transform<Short>();
    // The last five DIF stages stay within consecutive groups of 32 values.
    // Finish each group in registers, with no shared-memory round trips.
    for (unsigned half = t.degree / 2; half >= 32; half >>= 1) {
        const unsigned stride = t.degree / (2 * half);
        for (unsigned i = lane; i < t.degree / 2; i += stride_threads) {
            const unsigned offset = i & (half - 1);
            const unsigned lo = 2 * (i - offset) + offset;
            const uint32_t a = values[lo], b = values[lo + half];
            values[lo] = commit_add(a, b, prime.value);
            values[lo + half] = commit_mul(commit_sub(a, b, prime.value), roots[offset * stride], prime.value);
        }
        sync_transform<Short>();
    }
}

__device__ uint32_t forward_tail(Transform t, CommitPrime prime, const CommitTwiddle* roots,
                                 const uint32_t* values, unsigned k) {
    uint32_t x = values[k];
    #pragma unroll
    for (unsigned half = 16; half > 1; half >>= 1) {
        const uint32_t peer = __shfl_xor_sync(0xffffffffu, x, half);
        if (k & half) {
            const unsigned root = (k & (half - 1)) * (t.degree / (2 * half));
            x = commit_mul(commit_sub(peer, x, prime.value), roots[root], prime.value);
        } else {
            x = commit_add(x, peer, prime.value);
        }
    }
    const uint32_t peer = __shfl_xor_sync(0xffffffffu, x, 1);
    return (k & 1) ? commit_sub(peer, x, prime.value) : commit_add(x, peer, prime.value);
}

template <bool Negacyclic, bool Short, typename Source>
__global__ void forward(Transform t, Source source, size_t polynomials, uint32_t* output) {
    extern __shared__ uint32_t shared_values[];
    const unsigned group = Short ? threadIdx.x / 32 : 0;
    const unsigned lane = Short ? threadIdx.x % 32 : threadIdx.x;
    const unsigned stride_threads = Short ? 32 : blockDim.x;
    const size_t polynomial = (Short ? size_t(blockIdx.x) * short_transforms_per_block : blockIdx.x) + group;
    if (polynomial >= polynomials) return;
    auto* values = shared_values + group * t.degree;
    const auto prime = t.crt.primes[blockIdx.y];
    const auto* roots = t.roots + size_t(blockIdx.y) * 4 * t.degree;
    forward_head<Negacyclic, Short>(t, source, polynomial, lane, stride_threads, prime, roots, values);
    auto* dst = output + (blockIdx.y * polynomials + polynomial) * t.degree;
    for (unsigned k = lane; k < t.degree; k += stride_threads)
        dst[k] = forward_tail(t, prime, roots, values, k);
}

// Keep each tile of transformed one-hot rings in a CTA. Only the matrix
// partial sum leaves shared memory and registers.
constexpr unsigned onehot_columns = 8;
constexpr unsigned onehot_degree = 1024;

__global__ void onehot_products(Transform t, InnerLoader<SourceKind::OneHot> source,
                                unsigned batches, unsigned tiles, uint32_t* partials) {
    __shared__ uint32_t values[onehot_degree];
    const unsigned tile = blockIdx.x % tiles;
    const unsigned batch = blockIdx.x / tiles;
    const auto prime = t.crt.primes[blockIdx.y];
    const auto* roots = t.roots + size_t(blockIdx.y) * 4 * onehot_degree;
    const auto* matrix = t.matrix + size_t(blockIdx.y) * t.width * onehot_degree;
    uint64_t sums[onehot_degree / threads]{};
    for (unsigned column = tile * onehot_columns; column < (tile + 1) * onehot_columns; ++column) {
        forward_head<true, false>(t, source, size_t(batch) * t.width + column, threadIdx.x,
            threads, prime, roots, values);
        #pragma unroll
        for (unsigned i = 0; i < onehot_degree / threads; ++i) {
            const unsigned k = threadIdx.x + i * threads;
            sums[i] += uint64_t(forward_tail(t, prime, roots, values, k)) *
                matrix[size_t(column) * onehot_degree + k];
        }
        __syncthreads();
    }
    auto* dst = partials + ((size_t(blockIdx.y) * batches + batch) * tiles + tile) * onehot_degree;
    #pragma unroll
    for (unsigned i = 0; i < onehot_degree / threads; ++i)
        dst[threadIdx.x + i * threads] = commit_reduce(sums[i], prime);
}

__global__ void onehot_reduce(Transform t, unsigned batches, unsigned tiles,
                              const uint32_t* partials, uint32_t* products) {
    const unsigned batch = blockIdx.x / (onehot_degree / threads);
    const unsigned k = (blockIdx.x % (onehot_degree / threads)) * threads + threadIdx.x;
    const auto prime = t.crt.primes[blockIdx.y];
    const auto* src = partials + (size_t(blockIdx.y) * batches + batch) * tiles * onehot_degree + k;
    uint64_t sum = 0;
    for (unsigned tile = 0; tile < tiles; ++tile) sum += src[size_t(tile) * onehot_degree];
    products[(size_t(blockIdx.y) * batches + batch) * onehot_degree + k] = commit_reduce(sum, prime);
}

template <bool Short>
__global__ void inverse(Transform t, size_t polynomials, uint32_t* data) {
    extern __shared__ uint32_t shared_values[];
    const unsigned group = Short ? threadIdx.x / 32 : 0;
    const unsigned lane = Short ? threadIdx.x % 32 : threadIdx.x;
    const unsigned stride_threads = Short ? 32 : blockDim.x;
    const size_t polynomial = (Short ? size_t(blockIdx.x) * short_transforms_per_block : blockIdx.x) + group;
    if (polynomial >= polynomials) return;
    auto* values = shared_values + group * t.degree;
    const auto prime = t.crt.primes[blockIdx.y];
    const auto* roots = t.roots + (size_t(blockIdx.y) * 4 + 1) * t.degree;
    auto* dst = data + (blockIdx.y * polynomials + polynomial) * t.degree;
    for (unsigned k = lane; k < t.degree; k += stride_threads) values[k] = dst[k];
    sync_transform<Short>();
    for (unsigned half = 1; half < t.degree; half <<= 1) {
        const unsigned stride = t.degree / (2 * half);
        for (unsigned i = lane; i < t.degree / 2; i += stride_threads) {
            const unsigned offset = i & (half - 1);
            const unsigned lo = 2 * (i - offset) + offset;
            const uint32_t a = values[lo], b = commit_mul(values[lo + half], roots[offset * stride], prime.value);
            values[lo] = commit_add(a, b, prime.value);
            values[lo + half] = commit_sub(a, b, prime.value);
        }
        sync_transform<Short>();
    }
    for (unsigned k = lane; k < t.degree; k += stride_threads)
        dst[k] = commit_mul(values[k], roots[2 * t.degree + k], prime.value);
}

template <unsigned RowCount, unsigned BatchCount>
__device__ __forceinline__ void matrix_product_tile(Transform t, CommitPrime prime, size_t stride,
    const uint32_t* matrix, const uint32_t* rhs, uint32_t* dst,
    uint32_t (&partial)[RowCount][rhs_tile][splits][frequencies]) {
    uint64_t sums[RowCount][BatchCount]{};
    unsigned terms = 0;
    for (unsigned column = threadIdx.y; column < t.width; column += splits) {
        const size_t i = size_t(column) * t.degree;
        uint32_t input[BatchCount];
        #pragma unroll
        for (unsigned b = 0; b < BatchCount; ++b) input[b] = rhs[i + b * stride];
        #pragma unroll
        for (unsigned r = 0; r < RowCount; ++r) {
            const uint64_t a = matrix[i + r * stride];
            #pragma unroll
            for (unsigned b = 0; b < BatchCount; ++b) sums[r][b] += a * input[b];
        }
        // Each residue is below 2^30, so sixteen products plus the
        // previous reduced residue fit in 64 bits.
        if (++terms == 16) {
            #pragma unroll
            for (unsigned r = 0; r < RowCount; ++r) {
                #pragma unroll
                for (unsigned b = 0; b < BatchCount; ++b) sums[r][b] = commit_reduce(sums[r][b], prime);
            }
            terms = 0;
        }
    }
    #pragma unroll
    for (unsigned r = 0; r < RowCount; ++r) {
        #pragma unroll
        for (unsigned b = 0; b < BatchCount; ++b)
            partial[r][b][threadIdx.y][threadIdx.x] = commit_reduce(sums[r][b], prime);
    }
    __syncthreads();
    if (threadIdx.y == 0) {
        #pragma unroll
        for (unsigned r = 0; r < RowCount; ++r) {
            #pragma unroll
            for (unsigned b = 0; b < BatchCount; ++b) {
                uint32_t sum = partial[r][b][0][threadIdx.x];
                #pragma unroll
                for (unsigned s = 1; s < splits; ++s)
                    sum = commit_add(sum, partial[r][b][s][threadIdx.x], prime.value);
                dst[(size_t(b) * t.rows + r) * t.degree] = sum;
            }
        }
    }
}

template <unsigned RowCount>
__global__ void matrix_products(Transform t, const uint32_t* inputs, unsigned batches, uint32_t* output) {
    __shared__ uint32_t partial[RowCount][rhs_tile][splits][frequencies];
    const unsigned frequency_tiles = t.degree / frequencies;
    const unsigned k = (blockIdx.x % frequency_tiles) * frequencies + threadIdx.x;
    const unsigned row_tiles = t.rows / RowCount;
    const unsigned row = (blockIdx.x / frequency_tiles % row_tiles) * RowCount;
    const unsigned batch = (blockIdx.x / frequency_tiles / row_tiles) * rhs_tile;
    const auto prime = t.crt.primes[blockIdx.y];
    const size_t stride = size_t(t.width) * t.degree;
    const auto* matrix = t.matrix + (size_t(blockIdx.y) * t.rows + row) * stride + k;
    const auto* rhs = inputs + (size_t(blockIdx.y) * batches + batch) * stride + k;
    auto* dst = output + ((size_t(blockIdx.y) * batches + batch) * t.rows + row) * t.degree + k;
    // This condition is uniform across the block, including at the barrier.
    if (batch + 1 < batches)
        matrix_product_tile<RowCount, rhs_tile>(t, prime, stride, matrix, rhs, dst, partial);
    else
        matrix_product_tile<RowCount, 1>(t, prime, stride, matrix, rhs, dst, partial);
}

template <unsigned Primes, bool Quotient>
__global__ void reconstruct(CommitCrt crt, size_t count, const uint32_t* data, uint64_t* output,
                            const uint64_t* negacyclic) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint32_t residues[Primes];
    #pragma unroll
    for (unsigned p = 0; p < Primes; ++p) residues[p] = data[p * count + i];
    const uint64_t value = commit_reconstruct(residues, crt);
    if constexpr (Quotient) {
        // The two ring images differ by twice the polynomial quotient.
        const uint64_t delta = sub(value, negacyclic[i]);
        output[i] = (delta >> 1) + ((delta & 1) ? modulus / 2 + 1 : 0);
    } else {
        output[i] = value;
    }
}

template <unsigned Limbs>
__global__ void reconstruct_split(CommitCrt crt, size_t count, unsigned degree,
                                  const uint32_t* products, uint64_t* output) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const size_t base = (i / degree) * Limbs * degree + i % degree;
    const size_t stride = count * Limbs;
    uint64_t limbs[Limbs];
    #pragma unroll
    for (unsigned limb = 0; limb < Limbs; ++limb) {
        const size_t k = base + limb * degree;
        uint32_t residues[2] = {products[k], products[stride + k]};
        limbs[limb] = commit_reconstruct(residues, crt);
    }
    output[i] = commit_merge_matrix_limbs(limbs);
}

using U128 = unsigned __int128;

bool valid_matrix(CommitmentMatrix m) {
    return m.coefficients && m.rows && m.columns && m.degree >= 32 && m.degree <= 2048
        && !(m.degree & (m.degree - 1)) && size_t(m.rows) * m.columns <= INT32_MAX
        && size_t(m.rows) * m.degree < (size_t{1} << 31);
}

bool valid_digits(CommitmentDigits d) {
    return d.log_basis && d.log_basis <= 16 && d.count && d.count <= (64 + d.log_basis - 1) / d.log_basis + 1;
}

void make_roots(MatrixPlan& plan, bool negacyclic) {
    const auto t = plan.shape;
    plan.host_roots.resize(size_t(t.primes) * t.degree * 4);
    for (unsigned limb = 0; limb < t.primes; ++limb) {
        const uint32_t p = t.crt.primes[limb].value;
        const unsigned order = (negacyclic ? 2 : 1) * t.degree;
        uint32_t psi = 1;
        for (uint32_t a = 2; psi == 1; ++a) {
            const auto root = commit_pow(a, (p - 1) / order, p);
            if (commit_pow(root, order / 2, p) != 1) psi = root;
        }
        const uint32_t omega = negacyclic ? uint64_t(psi) * psi % p : psi;
        const uint32_t inverse_omega = commit_pow(omega, p - 2, p);
        const uint32_t twist = negacyclic ? psi : 1;
        const uint32_t inverse_twist = commit_pow(twist, p - 2, p);
        uint32_t f = 1, r = 1, g = 1, scale = commit_pow(t.degree, p - 2, p);
        auto* root = plan.host_roots.data() + size_t(limb) * 4 * t.degree;
        for (unsigned k = 0; k < t.degree; ++k) {
            root[k] = commit_twiddle(f, p);
            root[t.degree + k] = commit_twiddle(r, p);
            root[2 * t.degree + k] = commit_twiddle(g, p);
            root[3 * t.degree + k] = commit_twiddle(scale, p);
            f = uint64_t(f) * omega % p;
            r = uint64_t(r) * inverse_omega % p;
            g = uint64_t(g) * twist % p;
            scale = uint64_t(scale) * inverse_twist % p;
        }
    }
}

template <bool Negacyclic, typename Source>
void launch_forward(Transform t, Source source, size_t polynomials, uint32_t* data, cudaStream_t stream) {
    if (t.degree <= 256) {
        forward<Negacyclic, true><<<dim3(grid_for(polynomials, short_transforms_per_block), t.primes),
            32 * short_transforms_per_block, t.degree * short_transforms_per_block * sizeof(uint32_t), stream>>>
            (t, source, polynomials, data);
    } else {
        forward<Negacyclic, false><<<dim3(unsigned(polynomials), t.primes), threads,
            t.degree * sizeof(uint32_t), stream>>>(t, source, polynomials, data);
    }
}

void launch_inverse(Transform t, size_t polynomials, uint32_t* data, cudaStream_t stream) {
    if (t.degree <= 256) {
        inverse<true><<<dim3(grid_for(polynomials, short_transforms_per_block), t.primes),
            32 * short_transforms_per_block, t.degree * short_transforms_per_block * sizeof(uint32_t), stream>>>
            (t, polynomials, data);
    } else {
        inverse<false><<<dim3(unsigned(polynomials), t.primes), threads, t.degree * sizeof(uint32_t), stream>>>
            (t, polynomials, data);
    }
}

cudaError_t prepare_matrix(MatrixPlan& plan, CommitmentMatrix desc, unsigned batches,
                           unsigned bound, bool negacyclic, cudaStream_t stream,
                           unsigned limbs = 0, size_t scratch_bytes = scratch_target, unsigned input_tile = 1) {
    bool wide_fourth = false;
    const unsigned primes = limbs ? 2 : commit_prime_count(desc.degree, desc.columns, bound, wide_fourth);
    if (!primes) return cudaErrorInvalidValue;
    if (limbs) {
        const auto crt = commit_crt(2);
        const U128 twice_bound = (U128{1} << commit_matrix_limb_bits(limbs)) * desc.degree * desc.columns * bound;
        if (!negacyclic || desc.rows > unsigned(INT32_MAX) / limbs / desc.columns
            || twice_bound >= U128{crt.primes[0].value} * crt.primes[1].value)
            return cudaErrorInvalidValue;
        desc.rows *= limbs;
    }
    plan.limbs = limbs;
    const size_t polynomials = size_t(desc.rows) * desc.columns;
    const size_t batch_bytes = size_t(primes) * desc.degree * (size_t(desc.rows) + desc.columns / input_tile) * sizeof(uint32_t);
    const size_t slice = std::max<size_t>(1, scratch_bytes / batch_bytes);
    plan.batch_tile = unsigned(std::min({size_t(batches), slice, size_t(INT32_MAX) / std::max(desc.rows, desc.columns),
        size_t(INT32_MAX) / (size_t(desc.rows) * (desc.degree / frequencies))}));
    if (!plan.batch_tile) return cudaErrorInvalidValue;
    // Keep pairs within tiles. Only the final tile may contain an unpaired input.
    if (plan.batch_tile < batches && plan.batch_tile > 1)
        plan.batch_tile -= plan.batch_tile % rhs_tile;
    plan.shape = {desc.degree, desc.rows, desc.columns, primes, commit_crt(primes, wide_fourth), nullptr, nullptr};
    make_roots(plan, negacyclic);
    auto status = cudaMalloc(&plan.roots, plan.host_roots.size() * sizeof(CommitTwiddle));
    if (status != cudaSuccess) return status;
    status = cudaMalloc(&plan.transformed, size_t(primes) * polynomials * desc.degree * sizeof(uint32_t));
    if (status != cudaSuccess) return status;
    status = cudaMemcpyAsync(plan.roots, plan.host_roots.data(), plan.host_roots.size() * sizeof(CommitTwiddle),
                             cudaMemcpyHostToDevice, stream);
    if (status != cudaSuccess) return status;
    plan.shape.roots = plan.roots;
    plan.shape.matrix = plan.transformed;
    if (limbs == 2) {
        const SplitMatrixSource<2> source{desc.coefficients, commit_decomposition(2, commit_matrix_limb_bits(2))};
        launch_forward<true>(plan.shape, source, polynomials, plan.transformed, stream);
    } else if (limbs == 3) {
        const SplitMatrixSource<3> source{desc.coefficients, commit_decomposition(3, commit_matrix_limb_bits(3))};
        launch_forward<true>(plan.shape, source, polynomials, plan.transformed, stream);
    } else if (negacyclic) launch_forward<true>(plan.shape, MatrixSource{desc.coefficients}, polynomials, plan.transformed, stream);
    else launch_forward<false>(plan.shape, MatrixSource{desc.coefficients}, polynomials, plan.transformed, stream);
    return cudaGetLastError();
}

template <bool Negacyclic, bool Quotient = !Negacyclic, typename Source>
cudaError_t multiply(const MatrixPlan& plan, Source source, unsigned batches, uint32_t* inputs,
                     uint32_t* products, uint64_t* result, cudaStream_t stream,
                     const uint64_t* negacyclic = nullptr, const CommitmentTileEvents* events = nullptr) {
    const auto mark = [&](cudaEvent_t event) { return cudaEventRecordWithFlags(event, stream, cudaEventRecordExternal); };
    auto status = cudaSuccess;
    if (events && (status = mark(events->begin)) != cudaSuccess) return status;
    const auto t = plan.shape;
    const size_t input_rings = size_t(batches) * t.width;
    const size_t output_rings = size_t(batches) * t.rows;
    const size_t count = output_rings * t.degree;
    launch_forward<Negacyclic>(t, source, input_rings, inputs, stream);
    if (events && (status = mark(events->after_forward)) != cudaSuccess) return status;
    const unsigned tiles = grid_for(batches, rhs_tile) * (t.degree / frequencies);
    const dim3 block(frequencies, splits);
    // Small multi-row matrices share each transformed input across all rows.
    if (t.rows == 3 || (plan.limbs && t.rows % 3 == 0))
        matrix_products<3><<<dim3(tiles * (t.rows / 3), t.primes), block, 0, stream>>>(t, inputs, batches, products);
    else if (t.rows == 2 || (plan.limbs && t.rows % 2 == 0))
        matrix_products<2><<<dim3(tiles * (t.rows / 2), t.primes), block, 0, stream>>>(t, inputs, batches, products);
    else
        matrix_products<1><<<dim3(tiles * t.rows, t.primes), block, 0, stream>>>(t, inputs, batches, products);
    if (events && (status = mark(events->after_products)) != cudaSuccess) return status;
    launch_inverse(t, output_rings, products, stream);
    if (plan.limbs == 2) {
        const size_t coefficients = count / 2;
        reconstruct_split<2><<<grid_for(coefficients, threads), threads, 0, stream>>>(t.crt, coefficients, t.degree, products, result);
    } else if (plan.limbs == 3) {
        const size_t coefficients = count / 3;
        reconstruct_split<3><<<grid_for(coefficients, threads), threads, 0, stream>>>(t.crt, coefficients, t.degree, products, result);
    } else if (t.primes == 3)
        reconstruct<3, Quotient><<<grid_for(count, threads), threads, 0, stream>>>(
            t.crt, count, products, result, negacyclic);
    else
        reconstruct<4, Quotient><<<grid_for(count, threads), threads, 0, stream>>>(
            t.crt, count, products, result, negacyclic);
    return events ? mark(events->after_reconstruct) : cudaSuccess;
}

bool fuse_onehot(Transform t) {
    return t.degree == onehot_degree && t.rows == 1 && t.width % onehot_columns == 0;
}

cudaError_t multiply_onehot(const MatrixPlan& plan, InnerLoader<SourceKind::OneHot> source,
                            unsigned batches, uint32_t* inputs, uint32_t* products,
                            uint64_t* result, cudaStream_t stream, const CommitmentTileEvents* events) {
    const auto t = plan.shape;
    if (!fuse_onehot(t)) return multiply<true>(plan, source, batches, inputs, products, result, stream, nullptr, events);
    const unsigned tiles = t.width / onehot_columns;
    const auto mark = [&](cudaEvent_t event) {
        return cudaEventRecordWithFlags(event, stream, cudaEventRecordExternal);
    };
    if (events) {
        const auto status = mark(events->begin);
        if (status != cudaSuccess) return status;
    }
    onehot_products<<<dim3(batches * tiles, t.primes), threads, 0, stream>>>(t, source, batches, tiles, inputs);
    if (events) {
        const auto status = mark(events->after_forward);
        if (status != cudaSuccess) return status;
    }
    onehot_reduce<<<dim3(batches * (onehot_degree / threads), t.primes), threads, 0, stream>>>(
        t, batches, tiles, inputs, products);
    if (events) {
        const auto status = mark(events->after_products);
        if (status != cudaSuccess) return status;
    }
    launch_inverse(t, batches, products, stream);
    const size_t count = size_t(batches) * onehot_degree;
    if (t.primes == 3) reconstruct<3, false><<<grid_for(count, threads), threads, 0, stream>>>(
        t.crt, count, products, result, nullptr);
    else reconstruct<4, false><<<grid_for(count, threads), threads, 0, stream>>>(
        t.crt, count, products, result, nullptr);
    return events ? mark(events->after_reconstruct) : cudaGetLastError();
}

void free_matrix(MatrixPlan& plan) {
    if (plan.roots) cudaFree(plan.roots);
    if (plan.transformed) cudaFree(plan.transformed);
}

} // namespace

struct CommitmentPlan {
    MatrixPlan inner, outer, outer_cyclic;
    unsigned blocks{}, slice_count{}, digit_bits{}, inner_rows{}, onehot_k{};
    bool tensor{};
    CommitmentDigits inner_digits{}, outer_digits{};
    CommitDecomposition inner_decomposition{}, outer_decomposition{};
    CommitmentSlice* slices{};
    std::vector<CommitmentSlice> host_slices;
    std::vector<CompressionPlan> maps;
    std::vector<CommitmentStageView> stage_views;
    uint32_t* inputs{};
    uint32_t* products{};
    uint64_t* inner_image{};
    uint64_t* outer_image{}, *outer_quotients{};
};

namespace {
void free_compression(std::vector<CompressionPlan>& maps);
}

void free_commitment(CommitmentPlan* p) {
    if (!p) return;
    free_matrix(p->inner);
    free_matrix(p->outer);
    free_matrix(p->outer_cyclic);
    free_compression(p->maps);
    if (p->slices) cudaFree(p->slices);
    if (p->inputs) cudaFree(p->inputs);
    if (p->products) cudaFree(p->products);
    if (p->inner_image) cudaFree(p->inner_image);
    if (p->outer_image) cudaFree(p->outer_image);
    if (p->outer_quotients) cudaFree(p->outer_quotients);
    delete p;
}

namespace {

cudaError_t prepare_compression(std::vector<CompressionPlan>& maps, std::vector<CommitmentStageView>& views,
                                const CommitmentCompression* stages, unsigned count, size_t input,
                                size_t& input_words, size_t& output_words, cudaStream_t stream) {
    auto status = cudaSuccess;
    maps.resize(count);
    views.reserve(count);
    const auto account = [&](const MatrixPlan& m) {
        const size_t extent = size_t(m.shape.degree) * m.shape.primes;
        input_words = std::max(input_words, extent * m.shape.width);
        output_words = std::max(output_words, extent * m.shape.rows);
    };
    for (unsigned i = 0; i < count; ++i) {
        const auto desc = stages[i];
        auto& map = maps[i];
        map.input_coefficients = input;
        status = prepare_matrix(map.negacyclic, desc.matrix, 1, 1, true, stream);
        if (status != cudaSuccess) return status;
        account(map.negacyclic);

        const size_t output = size_t(desc.matrix.rows) * desc.matrix.degree;
        status = cudaMalloc(&map.packed, input * sizeof(uint64_t));
        if (status == cudaSuccess) status = cudaMalloc(&map.image, output * sizeof(uint64_t));
        if (status == cudaSuccess && desc.quotient_lift) {
            status = prepare_matrix(map.cyclic, desc.matrix, 1, 1, false, stream);
            if (status != cudaSuccess) return status;
            account(map.cyclic);
            status = cudaMalloc(&map.quotient, output * sizeof(uint64_t));
        }
        if (status != cudaSuccess) return status;
        views.push_back({map.packed, input * sizeof(uint64_t), map.image, map.quotient, output});
        input = output;
    }
    return status;
}

bool valid_compression(const CommitmentCompression* stages, unsigned count, size_t input) {
    if (count && !stages) return false;
    for (unsigned i = 0; i < count; ++i) {
        const auto matrix = stages[i].matrix;
        if (!valid_matrix(matrix) || matrix.rows != 1 || !input || input > SIZE_MAX / 64 ||
            matrix.columns != (input * 64 - 1) / matrix.degree + 1)
            return false;
        input = matrix.degree;
    }
    return true;
}

cudaError_t record_compression(const std::vector<CompressionPlan>& maps, const uint64_t* input,
                               uint32_t* inputs, uint32_t* products, cudaStream_t stream) {
    for (const auto& map : maps) {
        pack_negative_binary<<<grid_for(map.input_coefficients * 8, threads), threads, 0, stream>>>(
            input, map.input_coefficients, map.packed);
        const CompressionSource source{map.packed, map.input_coefficients * 64};
        auto status = multiply<true>(map.negacyclic, source, 1, inputs, products, map.image, stream);
        if (status == cudaSuccess && map.quotient)
            status = multiply<false>(map.cyclic, source, 1, inputs, products, map.quotient, stream, map.image);
        if (status != cudaSuccess) return status;
        input = map.image;
    }
    return cudaGetLastError();
}

void free_compression(std::vector<CompressionPlan>& maps) {
    for (auto& map : maps) {
        free_matrix(map.negacyclic);
        free_matrix(map.cyclic);
        if (map.packed) cudaFree(map.packed);
        if (map.image) cudaFree(map.image);
        if (map.quotient) cudaFree(map.quotient);
    }
}

} // namespace

static cudaError_t prepare(CommitmentPlan& p, const CommitmentSchedule& s, cudaStream_t stream) {
    p.blocks = s.blocks;
    p.inner_rows = s.inner.rows;
    p.digit_bits = s.recursive_digit_bits;
    p.tensor = s.tensor_pack_ext2;
    p.onehot_k = s.onehot_k;
    p.inner_digits = s.inner_digits;
    p.inner_decomposition = commit_decomposition(s.inner_digits.count, s.inner_digits.log_basis);
    const unsigned input_bound = p.onehot_k ? 1 : p.digit_bits && p.inner_digits.count == 1
        ? (1u << (p.digit_bits - 1)) * (p.tensor ? 2u : 1u)
        : 1u << (s.inner_digits.log_basis - 1);
    const unsigned limbs = !s.split_inner_matrix ? 0 : (p.digit_bits ? 2 : 3);
    const unsigned input_tile = s.onehot_k && s.inner.degree == onehot_degree &&
        s.inner.rows == 1 && s.inner.columns % onehot_columns == 0 ? onehot_columns : 1;
    auto status = prepare_matrix(p.inner, s.inner, s.blocks, input_bound, true, stream, limbs,
                                 s.inner_scratch_bytes ? s.inner_scratch_bytes : scratch_target, input_tile);
    if (status != cudaSuccess) return status;
    status = cudaMalloc(&p.inner_image, size_t(s.blocks) * s.inner.rows * s.inner.degree * sizeof(uint64_t));
    if (status != cudaSuccess) return status;
    size_t input_words = 0, output_words = 0;
    const auto account = [&](const MatrixPlan& m) {
        const size_t extent = size_t(m.batch_tile) * m.shape.degree * m.shape.primes;
        input_words = std::max(input_words, extent * m.shape.width);
        output_words = std::max(output_words, extent * m.shape.rows);
    };
    const size_t inner_extent = size_t(p.inner.batch_tile) * p.inner.shape.degree * p.inner.shape.primes;
    input_words = inner_extent * (p.inner.shape.width / input_tile);
    output_words = inner_extent * p.inner.shape.rows;
    if (s.slice_count) {
        p.slice_count = s.slice_count;
        p.outer_digits = s.outer_digits;
        p.outer_decomposition = commit_decomposition(s.outer_digits.count, s.outer_digits.log_basis);
        p.host_slices.assign(s.slices, s.slices + s.slice_count);
        status = cudaMalloc(&p.slices, size_t(s.slice_count) * sizeof(CommitmentSlice));
        if (status != cudaSuccess) return status;
        status = cudaMemcpyAsync(p.slices, p.host_slices.data(), size_t(s.slice_count) * sizeof(CommitmentSlice),
                                 cudaMemcpyHostToDevice, stream);
        if (status != cudaSuccess) return status;
        status = prepare_matrix(p.outer, s.outer, s.slice_count, 1u << (s.outer_digits.log_basis - 1), true, stream);
        if (status != cudaSuccess) return status;
        account(p.outer);
        size_t current = size_t(s.slice_count) * s.outer.rows * s.outer.degree;
        status = cudaMalloc(&p.outer_image, current * sizeof(uint64_t));
        if (status != cudaSuccess) return status;
        if (s.retain_outer_quotients) {
            status = prepare_matrix(p.outer_cyclic, s.outer, s.slice_count, 1u << (s.outer_digits.log_basis - 1),
                                    false, stream);
            if (status != cudaSuccess) return status;
            account(p.outer_cyclic);
            status = cudaMalloc(&p.outer_quotients, current * sizeof(uint64_t));
            if (status != cudaSuccess) return status;
        }
        status = prepare_compression(p.maps, p.stage_views, s.maps, s.map_count,
                                     current, input_words, output_words, stream);
        if (status != cudaSuccess) return status;
    }
    status = cudaMalloc(&p.inputs, input_words * sizeof(uint32_t));
    if (status != cudaSuccess) return status;
    return cudaMalloc(&p.products, output_words * sizeof(uint32_t));
}

cudaError_t prepare_commitment(CommitmentPlan** result, const CommitmentSchedule& s, cudaStream_t stream) {
    if (!result) return cudaErrorInvalidValue;
    *result = nullptr;
    if (!valid_matrix(s.inner) || !s.blocks || !s.positions_per_block || !valid_digits(s.inner_digits)
        || s.inner.columns != size_t(s.positions_per_block) * s.inner_digits.count
        || size_t(s.blocks) * s.inner.rows * s.inner.degree > SIZE_MAX / sizeof(uint64_t)
        || s.recursive_digit_bits > 8
        || (s.onehot_k && (s.onehot_k != 16 || s.inner_digits.count != 1
            || s.recursive_digit_bits || s.inner.degree % s.onehot_k || s.split_inner_matrix))
        || (s.tensor_pack_ext2 && (!s.recursive_digit_bits || s.inner.degree % 4)))
        return cudaErrorInvalidValue;
    if (s.slice_count) {
        if (!s.slices || !valid_matrix(s.outer) || s.inner.degree % s.outer.degree
            || !valid_digits(s.outer_digits) || (s.map_count && !s.maps))
            return cudaErrorInvalidValue;
        unsigned from = 0, largest = 0;
        for (unsigned i = 0; i < s.slice_count; ++i) {
            const auto slice = s.slices[i];
            if (slice.begin_block != from || slice.end_block <= from || slice.end_block > s.blocks)
                return cudaErrorInvalidValue;
            largest = std::max(largest, slice.end_block - from);
            from = slice.end_block;
        }
        if (from != s.blocks || s.outer.columns != size_t(largest) * s.inner.rows *
            (s.inner.degree / s.outer.degree) * s.outer_digits.count
            || size_t(s.slice_count) * s.outer.rows * s.outer.degree > SIZE_MAX / sizeof(uint64_t))
            return cudaErrorInvalidValue;
        if (!valid_compression(s.maps, s.map_count, size_t(s.slice_count) * s.outer.rows * s.outer.degree))
            return cudaErrorInvalidValue;
    } else if (s.outer.coefficients || s.map_count || s.retain_outer_quotients) {
        return cudaErrorInvalidValue;
    }
    auto* p = new (std::nothrow) CommitmentPlan;
    if (!p) return cudaErrorMemoryAllocation;
    cudaError_t status;
    try {
        status = prepare(*p, s, stream);
    } catch (const std::bad_alloc&) {
        status = cudaErrorMemoryAllocation;
    }
    if (status != cudaSuccess) {
        free_commitment(p);
        return status;
    }
    *result = p;
    return cudaSuccess;
}

cudaError_t record_commitment(CommitmentPlan* p, const void* device_source, size_t coefficients,
                              cudaStream_t stream, const CommitmentEvents* events) {
    if (!p || !device_source || !coefficients || coefficients > size_t(p->blocks) * p->inner.shape.degree *
        (p->inner.shape.width / p->inner_digits.count) || (p->tensor && coefficients % 2) ||
        (p->onehot_k && coefficients % p->onehot_k))
        return cudaErrorInvalidValue;
    const auto& a = p->inner;
    const size_t a_stride = size_t(a.shape.degree) * p->inner_rows;
    const size_t per_block = size_t(a.shape.degree) * (a.shape.width / p->inner_digits.count);
    const unsigned live_blocks = unsigned(1 + (coefficients - 1) / per_block);
    for (unsigned start = 0; start < live_blocks;) {
        const unsigned count = std::min(a.batch_tile, live_blocks - start);
        const InnerSource source{static_cast<const uint64_t*>(device_source),
                                 static_cast<const uint8_t*>(device_source), coefficients,
                                 p->digit_bits, 0, start, p->inner_digits.count, p->inner_decomposition};
        auto* output = p->inner_image + size_t(start) * a_stride;
        const auto* tile_events = events && start <= live_blocks / 2 && live_blocks / 2 < start + count
            ? events->inner_tile : nullptr;
        cudaError_t recorded;
        if (p->onehot_k) recorded = multiply_onehot(a, InnerLoader<SourceKind::OneHot>{source}, count, p->inputs,
            p->products, output, stream, tile_events);
        else if (!p->digit_bits) recorded = multiply<true>(a, InnerLoader<SourceKind::Dense>{source}, count, p->inputs, p->products,
                                                     output, stream, nullptr, tile_events);
        else if (p->tensor) recorded = multiply<true>(a, InnerLoader<SourceKind::Tensor>{source}, count, p->inputs, p->products,
                                                       output, stream, nullptr, tile_events);
        else recorded = multiply<true>(a, InnerLoader<SourceKind::Packed>{source}, count, p->inputs, p->products,
                                       output, stream, nullptr, tile_events);
        if (recorded != cudaSuccess) return recorded;
        start += count;
    }
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    if (live_blocks < p->blocks) {
        status = cudaMemsetAsync(p->inner_image + size_t(live_blocks) * a_stride, 0,
                                 size_t(p->blocks - live_blocks) * a_stride * sizeof(uint64_t), stream);
        if (status != cudaSuccess) return status;
    }
    if (events) {
        status = cudaEventRecordWithFlags(events->after_inner, stream, cudaEventRecordExternal);
        if (status != cudaSuccess) return status;
    }
    const auto& b = p->outer;
    const size_t b_stride = size_t(b.shape.degree) * b.shape.rows;
    for (unsigned start = 0; start < p->slice_count;) {
        const unsigned tile = p->outer_quotients ? std::min(b.batch_tile, p->outer_cyclic.batch_tile) : b.batch_tile;
        const unsigned count = std::min(tile, p->slice_count - start);
        const OuterSource source{p->inner_image, p->slices, a.shape.degree, p->inner_rows,
                                 p->outer_digits.count, start, p->outer_decomposition};
        auto* image = p->outer_image + size_t(start) * b_stride;
        status = multiply<true>(b, source, count, p->inputs, p->products, image, stream);
        if (status == cudaSuccess && p->outer_quotients)
            status = multiply<false>(p->outer_cyclic, source, count, p->inputs, p->products,
                p->outer_quotients + size_t(start) * b_stride, stream, image);
        if (status != cudaSuccess) return status;
        start += count;
    }
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    if (events) {
        status = cudaEventRecordWithFlags(events->after_outer, stream, cudaEventRecordExternal);
        if (status != cudaSuccess) return status;
    }
    status = record_compression(p->maps, p->outer_image, p->inputs, p->products, stream);
    if (status == cudaSuccess && events)
        status = cudaEventRecordWithFlags(events->after_compression, stream, cudaEventRecordExternal);
    return status;
}

CommitmentView commitment_view(const CommitmentPlan* p) {
    if (!p) return {};
    const size_t inner = size_t(p->blocks) * p->inner_rows * p->inner.shape.degree;
    const size_t outer = size_t(p->slice_count) * p->outer.shape.rows * p->outer.shape.degree;
    CommitmentView result{p->inner_image, inner, p->outer_image, outer,
                          outer ? p->outer_image : p->inner_image, outer ? outer : inner,
                          p->stage_views.data(), unsigned(p->stage_views.size()), p->digit_bits, p->outer_quotients, p->onehot_k};
    if (!p->stage_views.empty()) {
        result.public_payload = p->stage_views.back().image;
        result.public_coefficients = p->stage_views.back().coefficients;
    }
    return result;
}

namespace {

struct CenteredSource {
    const int64_t* values;

    __device__ uint32_t load(size_t polynomial, unsigned k, Transform t, CommitPrime prime) const {
        const int64_t value = values[polynomial * t.degree + k];
        const uint64_t magnitude = value < 0 ? uint64_t{0} - uint64_t(value) : uint64_t(value);
        const uint32_t residue = commit_reduce(magnitude, prime);
        return value < 0 && residue ? prime.value - residue : residue;
    }
};

} // namespace

struct RingProductPlan {
    MatrixPlan cyclic, negacyclic;
    RingProduct operation{};
    uint32_t* inputs{}, *products{};
    uint64_t* image{};
};

cudaError_t prepare_ring_product(RingProductPlan** out, CommitmentMatrix matrix, unsigned coefficient_bound,
                                 RingProduct operation, cudaStream_t stream) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    if (!valid_matrix(matrix) || !coefficient_bound || (operation != RingProduct::Cyclic &&
        operation != RingProduct::Negacyclic && operation != RingProduct::Quotient))
        return cudaErrorInvalidValue;
    auto* plan = new (std::nothrow) RingProductPlan;
    if (!plan) return cudaErrorMemoryAllocation;
    plan->operation = operation;
    auto status = cudaSuccess;
    if (operation != RingProduct::Cyclic)
        status = prepare_matrix(plan->negacyclic, matrix, 1, coefficient_bound, true, stream);
    if (status == cudaSuccess && operation != RingProduct::Negacyclic)
        status = prepare_matrix(plan->cyclic, matrix, 1, coefficient_bound, false, stream);
    const unsigned primes = std::max(plan->cyclic.shape.primes, plan->negacyclic.shape.primes);
    const size_t words = size_t(primes) * matrix.degree;
    if (status == cudaSuccess) status = cudaMalloc(&plan->inputs, words * matrix.columns * sizeof(uint32_t));
    if (status == cudaSuccess) status = cudaMalloc(&plan->products, words * matrix.rows * sizeof(uint32_t));
    if (status == cudaSuccess && operation == RingProduct::Quotient)
        status = cudaMalloc(&plan->image, size_t(matrix.degree) * matrix.rows * sizeof(uint64_t));
    if (status == cudaSuccess) *out = plan;
    else free_ring_product(plan);
    return status;
}

cudaError_t record_ring_product(const RingProductPlan* plan, const int64_t* centered, uint64_t* result,
                                cudaStream_t stream, uint64_t* negacyclic) {
    if (!plan || !centered || !result || (negacyclic && (negacyclic == result || plan->operation != RingProduct::Quotient)))
        return cudaErrorInvalidValue;
    const CenteredSource source{centered};
    auto status = cudaSuccess;
    if (plan->operation == RingProduct::Cyclic)
        status = multiply<false, false>(plan->cyclic, source, 1, plan->inputs, plan->products, result, stream);
    else if (plan->operation == RingProduct::Negacyclic)
        status = multiply<true>(plan->negacyclic, source, 1, plan->inputs, plan->products, result, stream);
    else {
        auto* reduced = negacyclic ? negacyclic : plan->image;
        status = multiply<true>(plan->negacyclic, source, 1, plan->inputs, plan->products, reduced, stream);
        if (status == cudaSuccess)
            status = multiply<false>(plan->cyclic, source, 1, plan->inputs, plan->products, result, stream, reduced);
    }
    return status == cudaSuccess ? cudaGetLastError() : status;
}

void free_ring_product(RingProductPlan* plan) {
    if (!plan) return;
    free_matrix(plan->cyclic);
    free_matrix(plan->negacyclic);
    cudaFree(plan->inputs);
    cudaFree(plan->products);
    cudaFree(plan->image);
    delete plan;
}

namespace {

struct OpeningDigitSource {
    const int8_t* values;

    __device__ uint32_t load(size_t polynomial, unsigned k, Transform t, CommitPrime prime) const {
        return commit_signed_residue(values[polynomial * t.degree + k], prime);
    }
};

} // namespace

struct OpeningMaterialPlan {
    MatrixPlan reduced, cyclic;
    std::vector<CompressionPlan> maps;
    std::vector<CommitmentStageView> views;
    uint32_t* inputs{}, *products{};
    uint64_t* image{}, *quotient{};
    size_t count{};
    size_t digits{};
};

cudaError_t prepare_opening_material(OpeningMaterialPlan** out, CommitmentMatrix matrix,
                                     unsigned digit_bits, bool quotient, const CommitmentCompression* maps,
                                     unsigned map_count, cudaStream_t stream) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    const size_t count = size_t(matrix.rows) * matrix.degree;
    if (!valid_matrix(matrix) || !digit_bits || digit_bits > 8 || !valid_compression(maps, map_count, count))
        return cudaErrorInvalidValue;
    for (unsigned i = 0; i < map_count; ++i)
        if (maps[i].quotient_lift != quotient) return cudaErrorInvalidValue;
    auto* plan = new (std::nothrow) OpeningMaterialPlan;
    if (!plan) return cudaErrorMemoryAllocation;
    plan->count = count;
    plan->digits = size_t(matrix.degree) * matrix.columns;
    cudaError_t status;
    try {
        const unsigned bound = 1u << (digit_bits - 1);
        status = prepare_matrix(plan->reduced, matrix, 1, bound, true, stream);
        if (status == cudaSuccess && quotient) status = prepare_matrix(plan->cyclic, matrix, 1, bound, false, stream);
        const size_t size = size_t(matrix.degree) * plan->reduced.shape.primes;
        size_t input_words = size * matrix.columns, output_words = size * matrix.rows;
        if (status == cudaSuccess) status = prepare_compression(plan->maps, plan->views, maps, map_count,
            count, input_words, output_words, stream);
        if (status == cudaSuccess) status = cudaMalloc(&plan->inputs, input_words * sizeof(uint32_t));
        if (status == cudaSuccess) status = cudaMalloc(&plan->products, output_words * sizeof(uint32_t));
        if (status == cudaSuccess) status = cudaMalloc(&plan->image, count * sizeof(uint64_t));
        if (status == cudaSuccess && quotient) status = cudaMalloc(&plan->quotient, count * sizeof(uint64_t));
    } catch (const std::bad_alloc&) {
        status = cudaErrorMemoryAllocation;
    }
    if (status == cudaSuccess) *out = plan;
    else free_opening_material(plan);
    return status;
}

cudaError_t record_opening_material(const OpeningMaterialPlan* plan, const int8_t* digits, cudaStream_t stream) {
    if (!plan || !digits) return cudaErrorInvalidValue;
    const OpeningDigitSource source{digits};
    auto status = multiply<true>(plan->reduced, source, 1, plan->inputs, plan->products, plan->image, stream);
    if (status == cudaSuccess && plan->quotient)
        status = multiply<false>(plan->cyclic, source, 1, plan->inputs, plan->products, plan->quotient, stream, plan->image);
    if (status == cudaSuccess)
        status = record_compression(plan->maps, plan->image, plan->inputs, plan->products, stream);
    return status;
}

OpeningMaterialView opening_material(const OpeningMaterialPlan* plan) {
    if (!plan) return {};
    const auto* payload = plan->views.empty() ? plan->image : plan->views.back().image;
    const size_t count = plan->views.empty() ? plan->count : plan->views.back().coefficients;
    return {plan->image, plan->quotient, plan->count, payload, count, plan->views.data(), unsigned(plan->views.size())};
}

size_t opening_material_digit_count(const OpeningMaterialPlan* plan) { return plan ? plan->digits : 0; }

void free_opening_material(OpeningMaterialPlan* plan) {
    if (!plan) return;
    free_matrix(plan->reduced);
    free_matrix(plan->cyclic);
    free_compression(plan->maps);
    cudaFree(plan->image);
    cudaFree(plan->quotient);
    cudaFree(plan->inputs);
    cudaFree(plan->products);
    delete plan;
}

} // namespace akita_cuda

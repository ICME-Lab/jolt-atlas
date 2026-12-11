#include "claims.cuh"
#include "layer.cuh"
#include "operand.cuh"

#include <algorithm>

namespace qwen_cuda {
namespace {

constexpr unsigned threads = 128, max_blocks = 2048;

__device__ void add(uint64_t* address, uint64_t value) {
    if (!value) return;
    auto* p = reinterpret_cast<unsigned long long*>(address);
    auto current = atomicAdd(p, 0ULL);
    for (;;) {
        const auto old = atomicCAS(p, current, akita_cuda::add(current, value));
        if (old == current) return;
        current = old;
    }
}

__device__ Ext weight(BasisAxis a, size_t index) {
    const size_t i = a.indices ? a.indices[index] : index / a.divisor % a.period;
    if (i == UINT32_MAX) return {};
    if (a.weights) return a.weights[i];
    Ext out{1, 0};
    for (unsigned j = 0; j < a.bits; ++j)
        out = out * (i >> j & 1 ? a.point[j] : Ext{1, 0} - a.point[j]);
    return out;
}

__global__ void gather(ClaimWeights input) {
    const ClaimForm form = input.forms[blockIdx.y];
    if (form.dimensions > 3 || form.count > input.largest_form) {
        if (!threadIdx.x && !blockIdx.x) atomicAnd(input.valid, 0u);
        return;
    }
    const Ext scale = form.mixing ? *form.mixing * form.constant : form.constant;
    for (size_t i = size_t(blockIdx.x) * threads + threadIdx.x; i < form.count;
         i += size_t(gridDim.x) * threads) {
        const size_t cell = form.cells ? form.cells[i] : form.start + i * form.stride;
        if (form.cells && cell == UINT32_MAX) continue;
        if (cell >= input.extent) {
            atomicAnd(input.valid, 0u);
            continue;
        }
        Ext value = scale;
        for (unsigned j = 0; j < form.dimensions; ++j) value = value * weight(form.axis[j], i);
        add(&input.coefficients[cell].c0, value.c0);
        add(&input.coefficients[cell].c1, value.c1);
    }
}

struct Scratch {
    ProductColumn* columns;
    ProductTerm* term;
    Ext* claim;
    void* product;
};

Scratch scratch(void* workspace, size_t& offset) {
    auto* bytes = static_cast<uint8_t*>(workspace);
    Scratch s{};
    if (bytes) {
        s.columns = reinterpret_cast<ProductColumn*>(bytes);
        s.term = reinterpret_cast<ProductTerm*>(bytes + 2 * sizeof(ProductColumn));
        s.claim = reinterpret_cast<Ext*>(bytes + ((2 * sizeof(ProductColumn) + sizeof(ProductTerm) + 15) & ~size_t{15}));
    }
    offset = ((2 * sizeof(ProductColumn) + sizeof(ProductTerm) + 15) & ~size_t{15}) + sizeof(Ext);
    s.product = bytes ? bytes + offset : nullptr;
    return s;
}

ProductInput product(DenseOpening in, Scratch s) {
    return {s.columns, s.term, 2, 1, in.variables, in.variables, nullptr,
            in.publish_shard ? s.claim : in.claim, in.transcript};
}

__global__ void initialize(DenseOpening in, Scratch out) {
    const unsigned first = unsigned(in.virtual_source);
    out.columns[first] = in.source;
    out.columns[1 - first] = {nullptr, in.weights.coefficients, in.weights.extent};
    *out.term = {nullptr, 0, 1};
}

struct Parts { Ext* values; unsigned count; };

__device__ Ext warp_sum(Ext v) {
    for (unsigned i = 16; i; i /= 2)
        v = v + Ext{__shfl_xor_sync(0xffffffff, v.c0, i), __shfl_xor_sync(0xffffffff, v.c1, i)};
    return v;
}

__global__ void partials(DenseOpening in, Parts out) {
    __shared__ Ext sums[threads / 32];
    const unsigned lane = threadIdx.x % 32;
    Ext sum{};
    const size_t count = min(in.source.live, in.weights.extent);
    for (size_t i = size_t(blockIdx.x) * threads + threadIdx.x; i < count; i += size_t(gridDim.x) * threads)
        sum = sum + column_value(in.source, i) * in.weights.coefficients[i];
    sum = warp_sum(sum);
    if (!lane) sums[threadIdx.x / 32] = sum;
    __syncthreads();
    const Ext total = warp_sum(lane < threads / 32 ? sums[lane] : Ext{});
    if (!threadIdx.x) out.values[blockIdx.x] = total;
}

__global__ void shard(Parts in, Ext* out) {
    Ext value{};
    for (unsigned i = threadIdx.x; i < in.count; i += 32) value = value + in.values[i];
    value = warp_sum(value);
    if (!threadIdx.x) *out = value;
}

unsigned digit_blocks(ProjectionDigitReduction in) {
    return unsigned(std::min<size_t>((in.weights.extent - 1) / threads + 1, max_blocks));
}

__global__ void batch(ClaimBatch in, unsigned bits) {
    __shared__ Ext sums[threads / 32];
    const unsigned lane = threadIdx.x % 32;
    Ext acc{};
    for (unsigned i = threadIdx.x; i < in.count; i += threads) {
        Ext scale{1, 0};
        for (unsigned b = 0; b < bits; ++b)
            scale = scale * (i >> b & 1 ? in.point[b] : Ext{1, 0} - in.point[b]);
        in.mixing[i] = scale;
        acc = acc + scale * *in.values[i];
    }
    acc = warp_sum(acc);
    if (!lane) sums[threadIdx.x / 32] = acc;
    __syncthreads();
    const Ext total = warp_sum(lane < threads / 32 ? sums[lane] : Ext{});
    if (!threadIdx.x) *in.combined = total;
}

__global__ void digit_partials(ProjectionDigitReduction in, Ext* out) {
    __shared__ Ext sums[threads / 32];
    const auto& digits = *in.digits;
    const unsigned lane = threadIdx.x % 32, d = blockIdx.y;
    const unsigned stride = d < in.count && digits.stride[d] ? digits.stride[d] : 1;
    Ext value{};
    for (size_t i = size_t(blockIdx.x) * threads + threadIdx.x; i < in.weights.extent;
         i += size_t(gridDim.x) * threads) {
        const Ext weight = in.weights.coefficients[i];
        if (d == in.count) value = value + weight;
        else if (weight.c0 || weight.c1) value = value + weight * Ext{digits.digit[d][i * stride], 0};
    }
    value = warp_sum(value);
    if (!lane) sums[threadIdx.x / 32] = value;
    __syncthreads();
    const Ext total = warp_sum(lane < threads / 32 ? sums[lane] : Ext{});
    if (!threadIdx.x) out[d * gridDim.x + blockIdx.x] = total;
}

__global__ void collect_digits(ProjectionDigitReduction in, ProjectionDigitResult out, Ext* parts, unsigned blocks) {
    const unsigned d = blockIdx.x;
    Ext value{};
    for (unsigned i = threadIdx.x; i < blocks; i += 32) value = value + parts[d * blocks + i];
    value = warp_sum(value);
    if (!threadIdx.x) {
        if (d == in.count) parts[d * blocks] = value;
        else out.evaluations[d] = value;
    }
}

__global__ void check_digits(ProjectionDigitReduction in, ProjectionDigitResult out, const Ext* mass) {
    Ext value = Ext{} - *mass * Ext{in.digits->bias, 0};
    for (unsigned i = 0; i < in.count; ++i)
        value = value + out.evaluations[i] * Ext{uint64_t{1} << (4 * i), 0};
    if (value.c0 != in.claim->c0 || value.c1 != in.claim->c1) atomicAnd(in.weights.valid, 0u);
}

bool supported(DenseOpening in) {
    return in.variables <= 30 && in.weights.extent && in.weights.extent <= (size_t{1} << in.variables);
}

} // namespace

cudaError_t record_claim_weights(ClaimWeights in, cudaStream_t stream) {
    if (in.count > 65535 || !in.coefficients || !in.extent || !in.valid ||
        in.extent > SIZE_MAX / sizeof(Ext) || (in.count && (!in.forms || !in.largest_form)))
        return cudaErrorInvalidValue;
    const auto clear = cudaMemsetAsync(in.coefficients, 0, in.extent * sizeof(Ext), stream);
    if (clear != cudaSuccess || !in.count) return clear;
    const unsigned blocks = unsigned(std::min<size_t>((in.largest_form + threads - 1) / threads, max_blocks));
    gather<<<dim3(blocks, in.count), threads, 0, stream>>>(in);
    return cudaPeekAtLastError();
}

cudaError_t record_claim_batch(ClaimBatch in, cudaStream_t stream) {
    if (!in.combined || (in.count && (!in.mixing || !in.values))) return cudaErrorInvalidValue;
    unsigned bits = 0;
    for (unsigned i = in.count ? in.count - 1 : 0; i; i >>= 1) ++bits;
    if (bits) {
        const auto status = record_challenges({in.transcript, in.point, bits, in.valid}, stream);
        if (status != cudaSuccess) return status;
    }
    batch<<<1, threads, 0, stream>>>(in, bits);
    return cudaPeekAtLastError();
}

size_t dense_opening_workspace_bytes(DenseOpening in) {
    if (!supported(in)) return 0;
    size_t offset;
    const auto s = scratch(nullptr, offset);
    return offset + std::max(product_workspace_bytes(product(in, s)),
                             in.publish_shard ? max_blocks * sizeof(Ext) : size_t{0});
}

cudaError_t record_dense_opening(DenseOpening in, DenseOpeningResult out, void* workspace,
                                size_t bytes, cudaStream_t stream) {
    const size_t need = dense_opening_workspace_bytes(in);
    if (!need || !workspace || bytes < need || uintptr_t(workspace) % alignof(Ext) ||
        (!in.claim && !in.publish_shard) || !in.transcript || !out.proof || !out.terminal ||
        (in.variables && !out.point) || in.source.live > (size_t{1} << in.variables)) return cudaErrorInvalidValue;
    size_t offset;
    const auto s = scratch(workspace, offset);
    auto status = record_claim_weights(in.weights, stream);
    if (status != cudaSuccess) return status;
    initialize<<<1, 1, 0, stream>>>(in, s);
    if (in.publish_shard) {
        const unsigned blocks = unsigned(std::min<size_t>((in.weights.extent + threads - 1) / threads, max_blocks));
        const Parts p{static_cast<Ext*>(s.product), blocks};
        partials<<<blocks, threads, 0, stream>>>(in, p);
        shard<<<1, 32, 0, stream>>>(p, s.claim);
        if (out.shard_claim) {
            status = cudaMemcpyAsync(out.shard_claim, s.claim, sizeof(Ext), cudaMemcpyDeviceToDevice, stream);
            if (status != cudaSuccess) return status;
        }
        status = record_field_message({in.transcript, s.claim, 1, out.proof}, stream);
        if (status != cudaSuccess) return status;
    }
    return record_product(product(in, s), {out.proof + 16 * unsigned(in.publish_shard), out.point, out.terminal,
        in.weights.valid}, s.product, bytes - offset, stream);
}

size_t projection_digits_workspace_bytes(ProjectionDigitReduction in) {
    if (!in.count || in.count > 16 || !in.weights.extent) return 0;
    return size_t(in.count + 1) * digit_blocks(in) * sizeof(Ext);
}

cudaError_t record_projection_digits(ProjectionDigitReduction in, ProjectionDigitResult out,
                                     void* workspace, size_t bytes, cudaStream_t stream) {
    const size_t need = projection_digits_workspace_bytes(in);
    if (!need || !workspace || bytes < need || !in.digits || !in.claim || !in.transcript ||
        !out.proof || !out.evaluations) return cudaErrorInvalidValue;
    const auto status = record_claim_weights(in.weights, stream);
    if (status != cudaSuccess) return status;
    const unsigned blocks = digit_blocks(in);
    auto* parts = static_cast<Ext*>(workspace);
    digit_partials<<<dim3(blocks, in.count + 1), threads, 0, stream>>>(in, parts);
    collect_digits<<<in.count + 1, 32, 0, stream>>>(in, out, parts, blocks);
    check_digits<<<1, 1, 0, stream>>>(in, out, parts + in.count * blocks);
    return record_field_message({in.transcript, out.evaluations, in.count, out.proof}, stream);
}

} // namespace qwen_cuda

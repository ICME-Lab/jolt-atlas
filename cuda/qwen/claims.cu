#include "claims.cuh"
#include "layer.cuh"
#include "operand.cuh"

#include <algorithm>

namespace qwen_cuda {
namespace {

constexpr unsigned threads = claim_threads, max_blocks = claim_form_max_blocks;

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

__device__ Ext equality(const Ext* point, unsigned bits, size_t index) {
    Ext out{1, 0};
    for (unsigned j = 0; j < bits; ++j)
        out = out * (index >> j & 1 ? point[j] : Ext{1, 0} - point[j]);
    return out;
}

__global__ void build_bases(ClaimBases in) {
    const auto block = in.grid.blocks[blockIdx.x];
    const auto basis = in.tables[block.form];
    const unsigned low = basis_low_bits(basis.bits), high = basis.bits - low;
    const size_t first = size_t{1} << low;
    const size_t count = first + (high ? size_t{1} << high : 0);
    for (size_t i = size_t(block.part) * threads + threadIdx.x; i < count;
         i += size_t(claim_blocks(count)) * threads) {
        basis.cache[i] = i < first ? equality(basis.point, low, i)
                                    : equality(basis.point + low, high, i - first);
    }
}

__device__ Ext weight(BasisAxis a, size_t index) {
    size_t i = a.indices ? a.indices[index] : index / a.divisor % a.period;
    if (a.triangular) {
        const size_t row = causal_row(index);
        i = a.triangular == 1 ? row : index - row * (row + 1) / 2;
    }
    if (i == UINT32_MAX) return {};
    if (a.weights) return a.weights[i];
    if (a.cache) {
        const unsigned low = basis_low_bits(a.bits), high = a.bits - low;
        const size_t first = size_t{1} << low;
        const Ext value = a.cache[i & (first - 1)];
        return high ? value * a.cache[first + ((i >> low) & ((size_t{1} << high) - 1))] : value;
    }
    return equality(a.point, a.bits, i);
}

// The Shout lookup suffix is a partition of the output. Each form owns one
// contiguous interval and initializes it directly, including zero weights.
__global__ void write_lookup_weights(ClaimWeights input) {
    const auto block = input.grid.blocks[blockIdx.x];
    const ClaimForm form = input.forms[block.form];
    const Ext scale = *form.mixing * form.constant;
    for (size_t i = size_t(block.part) * threads + threadIdx.x; i < form.count;
         i += size_t(claim_blocks(form.count)) * threads)
        input.coefficients[form.start + i] = scale * weight(form.axis[0], i + form.basis_offset);
}

__global__ void fill_weight_tiles(ClaimWeights in) {
    const size_t tile = blockIdx.x;
    const size_t start = tile * claim_weight_tile_rows;
    const size_t end = min(start + claim_weight_tile_rows, in.extent);
    const unsigned first = in.tiles.offsets[tile], last = in.tiles.offsets[tile + 1];
    for (size_t cell = start + threadIdx.x; cell < end; cell += blockDim.x) {
        Ext sum{};
        for (unsigned j = first; j < last; ++j) {
            const auto& form = in.tiles.forms[in.tiles.form_ids[j]];
            const size_t origin = form.start + form.source_offset * form.stride;
            if (cell < origin) continue;
            const size_t delta = cell - origin;
            const size_t i = delta / form.stride;
            const unsigned limb = unsigned(delta % form.stride);
            if (i >= form.count || limb >= max(1u, form.radix_limbs)) continue;
            Ext value = form.mixing ? *form.mixing * form.constant : form.constant;
            if (form.source_mixing) value = value * *form.source_mixing;
            const size_t position = form.padded_inner
                ? i / form.live_inner * form.padded_inner + i % form.live_inner : i + form.basis_offset;
            for (unsigned axis = 0; axis < form.dimensions; ++axis)
                value = value * weight(form.axis[axis], position);
            sum = sum + (limb ? value * Ext{uint64_t{1} << (4 * limb), 0} : value);
        }
        in.coefficients[cell] = sum;
    }
}

__global__ void gather(ClaimWeights input) {
    const auto block = input.grid.blocks ? input.grid.blocks[blockIdx.x] : ClaimBlock{blockIdx.y, blockIdx.x};
    const ClaimForm form = input.forms[block.form];
    if (form.dimensions > 3 || form.count > input.largest_form) {
        if (!threadIdx.x && !block.part) atomicAnd(input.valid, 0u);
        return;
    }
    Ext scale = form.mixing ? *form.mixing * form.constant : form.constant;
    if (form.source_mixing) scale = scale * *form.source_mixing;
    size_t begin = 0, end = form.count;
    if (form.clipped && !form.cells && !form.sequence && !form.causal_pairs &&
        !form.destination_width && !form.causal_pitch && form.stride) {
        const size_t first = form.start + form.source_offset * form.stride;
        const size_t limbs = max(1u, form.radix_limbs);
        const size_t clip_end = form.clip_begin + input.extent;
        if (first >= clip_end) return;
        end = min(end, (clip_end - first - 1) / form.stride + 1);
        if (form.clip_begin >= first + limbs)
            begin = (form.clip_begin - first - limbs) / form.stride + 1;
    }
    const unsigned blocks = input.grid.blocks ? claim_blocks(form.count) : gridDim.x;
    for (size_t i = begin + size_t(block.part) * threads + threadIdx.x; i < end;
         i += size_t(blocks) * threads) {
        const size_t logical = form.sequence ? sequence_value(form.sequence, i)
            : form.cells ? size_t(form.cells[i]) : i;
        if ((form.sequence && logical == SIZE_MAX) || (form.cells && logical == UINT32_MAX)) continue;
        size_t native = logical + form.source_offset;
        size_t pitch = form.stride;
        if (form.destination_width)
            native = form.destination_pitch
                ? logical / form.destination_width * form.destination_pitch + logical % form.destination_width
                : logical / form.destination_width;
        size_t origin = form.start;
        if (form.causal_pairs) {
            const size_t h = native / form.causal_pairs;
            native %= form.causal_pairs;
            if (form.planes) {
                const auto plane = form.planes[h];
                origin += plane.start;
                pitch = plane.stride;
            } else native = h * form.head_rows + causal_row(native);
        }
        Ext value{};
        bool evaluated = false;
        // The reconstructed radix column is one opening claim, even when it
        // contributes several consecutive low-nibble cells to Shout.
        for (unsigned limb = 0; limb < max(1u, form.radix_limbs); ++limb) {
            size_t cell = origin + native * (form.cells && !pitch ? 1 : pitch) + limb;
            if (form.clipped) {
                if (cell < form.clip_begin) continue;
                cell -= form.clip_begin;
                if (form.causal_pitch) {
                    if (cell >= form.causal_span) continue;
                    const size_t row = causal_row(cell);
                    if (row >= form.causal_pitch) continue;
                    cell += row * form.causal_pitch - row * (row + 1) / 2;
                }
                if (cell >= input.extent) continue;
            }
            if (input.score_head_pairs) {
                const size_t head = cell / input.score_head_pairs;
                const size_t local = cell - head * input.score_head_pairs;
                const size_t row = causal_row(local), pitch = input.score_head_pitch;
                if (head >= input.extent / (pitch * pitch)) continue;
                cell = head * pitch * pitch + local + row * pitch - row * (row + 1) / 2;
            }
            if (cell >= input.extent) {
                atomicAnd(input.valid, 0u);
                continue;
            }
            if (!evaluated) {
                const size_t position = form.padded_inner
                    ? i / form.live_inner * form.padded_inner + i % form.live_inner : i + form.basis_offset;
                value = scale;
                for (unsigned j = 0; j < form.dimensions; ++j) value = value * weight(form.axis[j], position);
                evaluated = true;
            }
            const Ext v = limb ? value * Ext{uint64_t{1} << (4 * limb), 0} : value;
            add(&input.coefficients[cell].c0, v.c0);
            add(&input.coefficients[cell].c1, v.c1);
        }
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

__global__ void maximum_sums(MaximumSums in) {
    __shared__ Ext sums[threads / 32];
    const unsigned lane = threadIdx.x % 32;
    const size_t base = size_t(blockIdx.x) * in.tokens;
    Ext acc{};
    for (unsigned i = threadIdx.x; i < in.tokens; i += threads) {
        const auto x = in.values[base + i];
        const uint64_t b = uint64_t(x);
        acc = acc + in.weights[base + i] * Ext{x < 0 ? akita_cuda::sub(0, 0 - b) : b, 0};
    }
    acc = warp_sum(acc);
    if (!lane) sums[threadIdx.x / 32] = acc;
    __syncthreads();
    acc = warp_sum(lane < threads / 32 ? sums[lane] : Ext{});
    if (!threadIdx.x) in.sums[blockIdx.x] = acc;
}

__global__ void check_total(CheckClaimTotal in) {
    Ext value{};
    for (unsigned i = threadIdx.x; i < in.count; i += 32)
        value = value + in.left[i] - (in.right ? in.right[i] : Ext{});
    value = warp_sum(value);
    if (!threadIdx.x && (value.c0 != in.expected->c0 || value.c1 != in.expected->c1))
        atomicAnd(in.valid, 0u);
}

__global__ void total(ClaimTotal in) {
    __shared__ Ext sums[threads / 32];
    const unsigned lane = threadIdx.x % 32;
    Ext acc{};
    for (unsigned i = threadIdx.x; i < in.count; i += threads) {
        const unsigned id = in.indices[i];
        acc = acc + *in.values[id] * in.mixing[id];
    }
    acc = warp_sum(acc);
    if (!lane) sums[threadIdx.x / 32] = acc;
    __syncthreads();
    acc = warp_sum(lane < threads / 32 ? sums[lane] : Ext{});
    if (!threadIdx.x) *in.value = acc;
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

template <unsigned Count>
__global__ void digit_partials_fused(ProjectionDigitReduction in, Ext* out) {
    __shared__ Ext sums[Count + 1][threads / 32];
    const auto& digits = *in.digits;
    const unsigned lane = threadIdx.x % 32;
    Ext result[Count + 1]{};
    unsigned strides[Count];
    #pragma unroll
    for (unsigned d = 0; d < Count; ++d) strides[d] = digits.stride[d] ? digits.stride[d] : 1;
    for (size_t i = size_t(blockIdx.x) * threads + threadIdx.x; i < in.weights.extent;
         i += size_t(gridDim.x) * threads) {
        const Ext weight = in.weights.coefficients[i];
        result[Count] = result[Count] + weight;
        if (weight.c0 || weight.c1) {
            #pragma unroll
            for (unsigned d = 0; d < Count; ++d)
                result[d] = result[d] + weight * Ext{digits.digit[d][i * strides[d]], 0};
        }
    }
    #pragma unroll
    for (unsigned d = 0; d <= Count; ++d) {
        const Ext sum = warp_sum(result[d]);
        if (!lane) sums[d][threadIdx.x / 32] = sum;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        #pragma unroll
        for (unsigned d = 0; d <= Count; ++d) {
            const Ext total = warp_sum(lane < threads / 32 ? sums[d][lane] : Ext{});
            if (!lane) out[d * gridDim.x + blockIdx.x] = total;
        }
    }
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
    return in.variables <= 30 && in.weights.extent && in.weights.extent <= (size_t{1} << in.variables)
        && in.source.live <= (size_t{1} << in.variables);
}

unsigned live_variables(DenseOpening in) {
    const auto extent = std::max(in.weights.extent, in.source.live);
    return extent == 1 ? 0 : 64 - __builtin_clzll(extent - 1);
}

} // namespace

cudaError_t record_claim_bases(ClaimBases in, cudaStream_t stream) {
    if (!in.tables || !in.grid.blocks || !in.grid.count) return cudaErrorInvalidValue;
    build_bases<<<in.grid.count, threads, 0, stream>>>(in);
    return cudaPeekAtLastError();
}

cudaError_t record_claim_weights(ClaimWeights in, cudaStream_t stream) {
    if (in.count > 65535 || !in.coefficients || !in.extent || !in.valid ||
        in.extent > SIZE_MAX / sizeof(Ext) || (in.count && (!in.forms || !in.largest_form)))
        return cudaErrorInvalidValue;
    if (in.tiles.offsets) {
        const size_t blocks = 1 + (in.extent - 1) / claim_weight_tile_rows;
        if (in.overwrite || blocks > INT32_MAX) return cudaErrorInvalidValue;
        fill_weight_tiles<<<unsigned(blocks), threads, 0, stream>>>(in);
        const auto status = cudaPeekAtLastError();
        if (status != cudaSuccess || !in.count) return status;
    } else if (!in.overwrite) {
        const auto clear = cudaMemsetAsync(in.coefficients, 0, in.extent * sizeof(Ext), stream);
        if (clear != cudaSuccess || !in.count) return clear;
    }
    if (!in.count) return cudaErrorInvalidValue;
    if (in.grid.blocks) {
        if (!in.grid.count) return cudaErrorInvalidValue;
        if (in.overwrite) write_lookup_weights<<<in.grid.count, threads, 0, stream>>>(in);
        else gather<<<in.grid.count, threads, 0, stream>>>(in);
    } else {
        if (in.overwrite) return cudaErrorInvalidValue;
        gather<<<dim3(claim_blocks(in.largest_form), in.count), threads, 0, stream>>>(in);
    }
    return cudaPeekAtLastError();
}

cudaError_t record_maximum_sums(MaximumSums in, cudaStream_t stream) {
    if (!in.weights || !in.values || !in.sums || !in.tokens || !in.heads) return cudaErrorInvalidValue;
    maximum_sums<<<in.heads, threads, 0, stream>>>(in);
    return cudaPeekAtLastError();
}

cudaError_t record_check_claim_total(CheckClaimTotal in, cudaStream_t stream) {
    if (!in.expected || !in.valid || (in.count && !in.left)) return cudaErrorInvalidValue;
    check_total<<<1, 32, 0, stream>>>(in);
    return cudaPeekAtLastError();
}

cudaError_t record_claim_total(ClaimTotal in, cudaStream_t stream) {
    if (!in.value || (in.count && (!in.values || !in.indices || !in.mixing))) return cudaErrorInvalidValue;
    total<<<1, threads, 0, stream>>>(in);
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
    return offset + std::max(product_workspace_bytes(product(in, s), live_variables(in)),
                             in.publish_shard ? max_blocks * sizeof(Ext) : size_t{0});
}

cudaError_t record_dense_opening(DenseOpening in, DenseOpeningResult out, void* workspace,
                                size_t bytes, cudaStream_t stream) {
    const size_t need = dense_opening_workspace_bytes(in);
    if (!need || !workspace || bytes < need || uintptr_t(workspace) % alignof(Ext) ||
        (!in.claim && !in.publish_shard) || !in.transcript || !out.proof || !out.terminal ||
        (in.variables && !out.point)) return cudaErrorInvalidValue;
    size_t offset;
    const auto s = scratch(workspace, offset);
    auto status = in.weights_ready ? cudaSuccess : record_claim_weights(in.weights, stream);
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
    status = record_product(product(in, s), {out.proof + 16 * unsigned(in.publish_shard), out.point, out.terminal,
        in.weights.valid}, s.product, bytes - offset, stream, live_variables(in));
    if (status == cudaSuccess && out.evaluation)
        status = cudaMemcpyAsync(out.evaluation, out.terminal + unsigned(in.virtual_source), sizeof(Ext),
                                cudaMemcpyDeviceToDevice, stream);
    return status;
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
    switch (in.count) {
        case 1: digit_partials_fused<1><<<blocks, threads, 0, stream>>>(in, parts); break;
        case 2: digit_partials_fused<2><<<blocks, threads, 0, stream>>>(in, parts); break;
        case 3: digit_partials_fused<3><<<blocks, threads, 0, stream>>>(in, parts); break;
        case 4: digit_partials_fused<4><<<blocks, threads, 0, stream>>>(in, parts); break;
        case 5: digit_partials_fused<5><<<blocks, threads, 0, stream>>>(in, parts); break;
        case 6: digit_partials_fused<6><<<blocks, threads, 0, stream>>>(in, parts); break;
        default: digit_partials<<<dim3(blocks, in.count + 1), threads, 0, stream>>>(in, parts); break;
    }
    collect_digits<<<in.count + 1, 32, 0, stream>>>(in, out, parts, blocks);
    check_digits<<<1, 1, 0, stream>>>(in, out, parts + in.count * blocks);
    return record_field_message({in.transcript, out.evaluations, in.count, out.proof}, stream);
}

} // namespace qwen_cuda

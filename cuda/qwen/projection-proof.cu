#include "projection-proof.cuh"
#include "layer.cuh"
#include "operand.cuh"

namespace qwen_cuda {
namespace {

constexpr unsigned threads = 128, axis_chunk = 32;

unsigned bits(unsigned n) {
    unsigned result = 0;
    for (auto i = n - 1; i; i >>= 1) ++result;
    return result;
}

__device__ unsigned device_bits(unsigned n) { return n ? 32 - __clz(n - 1) : 0; }

struct Arena {
    uint8_t* memory;
    size_t bytes{};
    template<class T> T* take(size_t count) {
        bytes = (bytes + alignof(T) - 1) & ~(alignof(T) - 1);
        auto* value = memory ? reinterpret_cast<T*>(memory + bytes) : nullptr;
        bytes += count * sizeof(T);
        return value;
    }
};

struct Scratch {
    Ext *row, *column, *parts, *result_parts, *inner, *mixing, *mix, *claim;
    ProductColumn* columns;
    ProductTerm* terms;
    void* work;
};

bool supported(ProjectionBatch in) {
    return in.count && in.count < 32768 && in.result_count && in.result_count < 65536 &&
        in.max_tokens && in.max_tokens <= 65535 && in.max_output && in.max_output <= 8192 &&
        in.inner_variables <= 14;
}

unsigned axis_tiles(ProjectionBatch in) {
    return ((in.max_tokens > in.max_output ? in.max_tokens : in.max_output) + axis_chunk - 1) / axis_chunk;
}

ProductInput product(ProjectionBatch in, Scratch s) {
    return {s.columns, s.terms, 2 * in.count, in.count, in.inner_variables, in.inner_variables,
            nullptr, s.claim, in.transcript};
}

Scratch scratch(Arena& a, ProjectionBatch in) {
    const size_t inner = size_t{1} << in.inner_variables;
    Scratch s{a.take<Ext>(size_t(in.count) * in.max_tokens), a.take<Ext>(size_t(in.count) * in.max_output),
        a.take<Ext>(2 * size_t(in.count) * axis_tiles(in) * inner),
        a.take<Ext>(size_t(in.result_count) * axis_tiles(in)),
        a.take<Ext>(2 * size_t(in.count) * inner), a.take<Ext>(bits(in.count)),
        a.take<Ext>(in.count), a.take<Ext>(1), a.take<ProductColumn>(2 * in.count),
        a.take<ProductTerm>(in.count), nullptr};
    a.take<Ext>(0);
    s.work = a.take<uint8_t>(product_workspace_bytes(product(in, s)));
    return s;
}

__device__ Ext eq(const Ext* point, unsigned n, size_t i) {
    Ext result{1, 0};
    for (unsigned j = 0; j < n; ++j, i >>= 1)
        result = result * (i & 1 ? point[j] : Ext{1, 0} - point[j]);
    return result;
}

__device__ Ext warp(Ext v) {
    for (unsigned i = 16; i; i >>= 1)
        v = v + Ext{__shfl_xor_sync(0xffffffffu, v.c0, i), __shfl_xor_sync(0xffffffffu, v.c1, i)};
    return v;
}

__device__ Ext sum_block(Ext v) {
    __shared__ Ext parts[threads / 32];
    const unsigned lane = threadIdx.x % 32;
    v = warp(v);
    if (!lane) parts[threadIdx.x / 32] = v;
    __syncthreads();
    return warp(lane < threads / 32 ? parts[lane] : Ext{});
}

__device__ bool admitted(ProjectionBatch in, ProjectionProofJob job) {
    return job.tokens && job.tokens <= in.max_tokens && job.width && job.width <= in.max_output &&
        job.inner && device_bits(job.inner) == in.inner_variables && job.shift <= 32 &&
        job.first_result <= in.result_count && job.result_count <= in.result_count - job.first_result;
}

__global__ void basis(ProjectionBatch in, ProjectionBatchOutput out, Scratch s) {
    const auto job = in.jobs[blockIdx.y];
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!admitted(in, job)) {
        if (!i) atomicAnd(out.valid, 0u);
        return;
    }
    const unsigned columns = device_bits(job.width);
    const auto* row = in.given_points ? job.given_point + columns : out.token_point;
    const auto* column = in.given_points ? job.given_point : out.output_point;
    if (i < job.tokens) s.row[size_t(blockIdx.y) * in.max_tokens + i] = eq(row, device_bits(job.tokens), i);
    if (i < job.width) s.column[size_t(blockIdx.y) * in.max_output + i] = eq(column, columns, i);
}

__global__ void operands(ProjectionBatch in, Scratch s, unsigned tiles, unsigned inner) {
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= inner) return;
    const unsigned plane = blockIdx.z, index = plane / 2;
    const bool right = plane & 1;
    const auto job = in.jobs[index];
    Ext value{};
    if (admitted(in, job) && col < job.inner) {
        const unsigned axis = right ? job.width : job.tokens;
        const auto matrix = right ? job.weights : job.activations;
        const auto* weights = right ? s.column + size_t(index) * in.max_output : s.row + size_t(index) * in.max_tokens;
        const auto first = min(axis, blockIdx.y * axis_chunk), last = min(axis, first + axis_chunk);
        for (unsigned row = first; row < last; ++row)
            value = value + weights[row] * column_value(matrix, size_t(row) * job.inner + col);
    }
    s.parts[(size_t(plane) * tiles + blockIdx.y) * inner + col] = value;
}

__global__ void combine_operands(ProjectionBatch in, Scratch s, unsigned tiles, unsigned inner) {
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= inner) return;
    const unsigned plane = blockIdx.y, index = plane / 2;
    const auto job = in.jobs[index];
    const bool ok = admitted(in, job);
    const unsigned axis = ok ? (plane & 1 ? job.width : job.tokens) : 0;
    const unsigned used = (axis + axis_chunk - 1) / axis_chunk;
    Ext value{};
    for (unsigned j = 0; j < used; ++j) value = value + s.parts[(size_t(plane) * tiles + j) * inner + col];
    s.inner[size_t(plane) * inner + col] = value;
    if (!col) s.columns[plane] = {nullptr, s.inner + size_t(plane) * inner, inner};
}

__global__ void result_parts(ProjectionBatch in, ProjectionBatchOutput out, Scratch s, unsigned tiles) {
    const unsigned term = blockIdx.y;
    const auto matrix = in.results[term];
    if (matrix.given) return;
    Ext total{};
    if (matrix.job < in.count && admitted(in, in.jobs[matrix.job])) {
        const auto job = in.jobs[matrix.job];
        const auto* rows = s.row + size_t(matrix.job) * in.max_tokens;
        const auto* columns = s.column + size_t(matrix.job) * in.max_output;
        const unsigned first = min(job.tokens, blockIdx.x * axis_chunk);
        const unsigned end = min(job.tokens, first + axis_chunk);
        for (size_t i = threadIdx.x; i < size_t(end - first) * job.width; i += threads) {
            const unsigned row = first + i / job.width, col = i % job.width;
            total = total + rows[row] * columns[col] * column_value(matrix.values, size_t(row) * job.width + col);
        }
    } else if (!threadIdx.x) atomicAnd(out.valid, 0u);
    const Ext result = sum_block(total);
    if (!threadIdx.x) s.result_parts[size_t(term) * tiles + blockIdx.x] = result;
}

__global__ void result_values(ProjectionBatch in, ProjectionBatchOutput out, Scratch s, unsigned tiles) {
    const unsigned term = threadIdx.x + blockIdx.x * blockDim.x;
    if (term >= in.result_count) return;
    if (const auto* given = in.results[term].given) {
        out.result_values[term] = *given;
        return;
    }
    Ext total{};
    for (unsigned i = 0; i < tiles; ++i) total = total + s.result_parts[size_t(term) * tiles + i];
    out.result_values[term] = total;
}

__global__ void batch_claim(ProjectionBatch in, ProjectionBatchOutput out, Scratch s, unsigned mix_bits) {
    Ext total{};
    for (unsigned i = threadIdx.x; i < in.count; i += threads) {
        const auto job = in.jobs[i];
        if (!admitted(in, job)) continue;
        const Ext mix = eq(s.mixing, mix_bits, i);
        s.mix[i] = mix;
        s.terms[i] = {s.mix + i, 2 * i, 2 * i + 1};
        Ext value{};
        if (job.shift) {
            Ext rows{}, outputs{};
            for (unsigned j = 0; j < job.tokens; ++j) rows = rows + s.row[size_t(i) * in.max_tokens + j];
            for (unsigned j = 0; j < job.width; ++j) outputs = outputs + s.column[size_t(i) * in.max_output + j];
            value = value - rows * outputs * Ext{uint64_t{1} << (job.shift - 1), 0};
        }
        for (unsigned n = job.first_result; n < job.first_result + job.result_count; ++n) {
            const auto term = in.results[n];
            const uint64_t raw = uint64_t(term.coefficient);
            const Ext coefficient{term.coefficient < 0 ? akita_cuda::sub(0, uint64_t{0} - raw) : raw, 0};
            if (term.job != i) atomicAnd(out.valid, 0u);
            value = value + out.result_values[n] * coefficient;
        }
        total = total + mix * value;
    }
    const Ext result = sum_block(total);
    if (!threadIdx.x) *s.claim = result;
}

} // namespace

size_t projection_batch_workspace_bytes(ProjectionBatch in) {
    if (!supported(in)) return 0;
    Arena a{nullptr};
    scratch(a, in);
    return a.bytes;
}

cudaError_t record_projection_batch(ProjectionBatch in, ProjectionBatchOutput out, void* workspace,
                                    size_t bytes, cudaStream_t stream) {
    const size_t need = projection_batch_workspace_bytes(in);
    if (!need || !workspace || bytes < need || uintptr_t(workspace) % alignof(Ext) ||
        !in.jobs || !in.results || !in.transcript || !out.proof || !out.token_point || !out.output_point ||
        !out.inner_point || !out.result_values || !out.terminal_values || !out.valid) return cudaErrorInvalidValue;
    Arena a{static_cast<uint8_t*>(workspace)};
    const auto s = scratch(a, in);
    auto status = cudaSuccess;
    if (!in.given_points) {
        status = record_challenges({in.transcript, out.token_point, bits(in.max_tokens), out.valid}, stream);
        if (status == cudaSuccess)
            status = record_challenges({in.transcript, out.output_point, bits(in.max_output), out.valid}, stream);
    }
    if (status != cudaSuccess) return status;
    const unsigned axis = in.max_tokens > in.max_output ? in.max_tokens : in.max_output;
    const unsigned inner = 1u << in.inner_variables, tiles = axis_tiles(in);
    basis<<<dim3((axis + threads - 1) / threads, in.count), threads, 0, stream>>>(in, out, s);
    operands<<<dim3((inner + threads - 1) / threads, tiles, 2 * in.count), threads, 0, stream>>>(in, s, tiles, inner);
    combine_operands<<<dim3((inner + threads - 1) / threads, 2 * in.count), threads, 0, stream>>>(in, s, tiles, inner);
    result_parts<<<dim3(tiles, in.result_count), threads, 0, stream>>>(in, out, s, tiles);
    result_values<<<(in.result_count + threads - 1) / threads, threads, 0, stream>>>(in, out, s, tiles);
    status = record_field_message({in.transcript, out.result_values, in.result_count, out.proof}, stream);
    if (status == cudaSuccess) status = record_challenges({in.transcript, s.mixing, bits(in.count), out.valid}, stream);
    if (status != cudaSuccess) return status;
    batch_claim<<<1, threads, 0, stream>>>(in, out, s, bits(in.count));
    const auto p = product(in, s);
    return record_product(p, {out.proof + size_t(in.result_count) * 16, out.inner_point, out.terminal_values, out.valid},
        s.work, product_workspace_bytes(p), stream);
}

} // namespace qwen_cuda

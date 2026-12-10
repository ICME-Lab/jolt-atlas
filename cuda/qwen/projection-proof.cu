#include "projection.cuh"
#include "product.cuh"
#include "duplex.cuh"
#include "proof_wire.cuh"

#include <algorithm>
#include <new>
#include <vector>

namespace qwen_cuda {
namespace {

constexpr unsigned max_matrices = 32, threads = 128;

unsigned log_ceil(unsigned n) { return n > 1 ? 32 - unsigned(__builtin_clz(n - 1)) : 0; }
unsigned result_count(const ProjectionMatrix& x) { return x.residual.rows ? 5 : 4; }

bool shape(const ProjectionMatrix* matrices, unsigned count) {
    if (!matrices || !count || count > max_matrices) return false;
    const unsigned inner = log_ceil(matrices[0].activations.columns);
    for (unsigned i = 0; i < count; ++i) {
        const auto& m = matrices[i];
        if (!m.activations.rows || !m.activations.columns || !m.weights.rows ||
            m.weights.columns != m.activations.columns || log_ceil(m.weights.columns) != inner ||
            inner > 30 || m.activations.rows > 65535 * 64 || m.weights.rows > 65535 * 64)
            return false;
        const unsigned rows = m.activations.rows, columns = m.weights.rows;
        const auto matrix = [&](MatrixView a) {
            return a.rows == rows && a.columns == columns;
        };
        if (!matrix(m.rounded) || (m.residual.rows && !matrix(m.residual))) return false;
        for (const auto r : m.remainder) if (!matrix(r)) return false;
    }
    return true;
}

__global__ void draw_axes(ProjectionProof output, unsigned t, unsigned o,
                          unsigned pool_t, unsigned pool_o) {
    akita_cuda::DuplexWarp state(*output.transcript);
    bool ok = true;
    if (t) ok = akita_cuda::draw_extensions(state, output.token_point, t, pool_t);
    if (o) ok &= akita_cuda::draw_extensions(state, output.output_point, o, pool_o);
    state.store(*output.transcript);
    if (!threadIdx.x) *output.valid &= unsigned(ok);
}

__global__ void dot(const Ext* left, const Ext* right, unsigned count, Ext* out) {
    ProductSum sum;
    for (unsigned i = threadIdx.x; i < count; i += threads) sum.add(left[i], right[i]);
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __shared__ Ext parts[threads / 32];
    auto value = sum.value();
    for (unsigned step = 16; step; step >>= 1)
        value = value + Ext{__shfl_down_sync(0xffffffffu, value.c0, step),
                            __shfl_down_sync(0xffffffffu, value.c1, step)};
    if (!lane) parts[warp] = value;
    __syncthreads();
    if (!threadIdx.x) {
        for (unsigned i = 1; i < threads / 32; ++i) parts[0] = parts[0] + parts[i];
        *out = parts[0];
    }
}

__global__ void bind_results(ProjectionProof out, unsigned results, Ext* mix, unsigned mixing,
                             unsigned pool) {
    const unsigned lane = threadIdx.x;
    akita_cuda::DuplexWarp state(*out.transcript);
    for (unsigned begin = 0; begin < results; begin += 16) {
        const unsigned count = min(16u, results - begin);
        Ext value{};
        if (lane < 2 * count) {
            const unsigned i = begin + lane / 2;
            value = out.result_evaluations[i];
            if (!(lane & 1)) akita_cuda::encode_extension(out.proof + 16 * i, value);
        }
        state.absorb_words(lane & 1 ? value.c1 : value.c0, 2 * count);
    }
    bool ok = true;
    if (mixing) ok = akita_cuda::draw_extensions(state, mix, mixing, pool);
    state.store(*out.transcript);
    if (!lane) *out.valid &= unsigned(ok);
}

struct ResultGroup {
    unsigned rows, columns, t, o, begin;
    bool has_residual;
};

__device__ Ext prefix(const Ext* v, unsigned bits, unsigned n) {
    if (n == (1u << bits)) return one;
    Ext total{}, higher = one;
    for (unsigned i = bits; i-- > 0;) {
        const auto r = v[i];
        if ((n >> i) & 1) {
            total = total + higher * (one - r);
            higher = higher * r;
        } else higher = higher * (one - r);
    }
    return total;
}

__global__ void compose(ProjectionProof out, const ResultGroup* groups, unsigned count,
                         const Ext* mix, unsigned mixing, Term* terms, Ext* claim) {
    const unsigned lane = threadIdx.x;
    Ext value{};
    if (lane < count) {
        const auto g = groups[lane];
        const auto* values = out.result_evaluations + g.begin;
        Ext combined = values[0] * Ext{1024, 0};
        if (g.has_residual) combined = combined - values[1] * Ext{1024, 0};
        const auto* digits = values + (g.has_residual ? 2 : 1);
        combined = combined + digits[0] + digits[1] * Ext{16, 0} + digits[2] * Ext{256, 0}
            - Ext{512, 0} * prefix(out.token_point, g.t, g.rows) * prefix(out.output_point, g.o, g.columns);
        Ext weight = one;
        for (unsigned i = 0; i < mixing; ++i)
            weight = weight * ((lane >> i) & 1 ? mix[i] : one - mix[i]);
        terms[lane] = {weight, 2 * lane, 2 * lane + 1};
        value = weight * combined;
    }
    for (unsigned step = 16; step; step >>= 1)
        value = value + Ext{__shfl_down_sync(0xffffffffu, value.c0, step),
                            __shfl_down_sync(0xffffffffu, value.c1, step)};
    if (!lane) *claim = value;
}

} // namespace

struct ProjectionPlan {
    std::vector<ProjectionMatrix> matrices;
    ProjectionProof output;
    unsigned t{}, o{}, inner{}, mixing{}, results{};
    Ext *rows{}, *columns{}, *work{}, *partial{}, *factors{}, *claim{}, *mix{};
    Term* terms{};
    ResultGroup* groups{};
    ProductPlan* product{};
    void* product_workspace{};
    void* scratch{};

    ~ProjectionPlan() {
        free_product(product);
        for (void* p : {scratch, product_workspace, static_cast<void*>(terms), static_cast<void*>(groups)})
            if (p) cudaFree(p);
    }
};

size_t projection_proof_bytes(const ProjectionMatrix* matrices, unsigned count) {
    if (!shape(matrices, count)) return 0;
    size_t words = 2 * (log_ceil(matrices[0].activations.columns) + count);
    for (unsigned i = 0; i < count; ++i) words += result_count(matrices[i]);
    return 16 * words;
}

cudaError_t prepare_projection(ProjectionPlan** out, const ProjectionMatrix* matrices,
                                unsigned count, ProjectionProof output) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    if (!shape(matrices, count) || !output.transcript || !output.proof ||
        !output.result_evaluations || !output.factor_evaluations || !output.valid) return cudaErrorInvalidValue;
    auto* plan = new (std::nothrow) ProjectionPlan;
    if (!plan) return cudaErrorMemoryAllocation;
    auto status = cudaSuccess;
    try {
        plan->matrices.assign(matrices, matrices + count);
        plan->output = output;
        plan->inner = log_ceil(matrices[0].activations.columns);
        plan->mixing = log_ceil(count);
        std::vector<ResultGroup> groups;
        size_t partials = 0;
        for (const auto& m : plan->matrices) {
            const auto t = log_ceil(m.activations.rows), o = log_ceil(m.weights.rows);
            groups.push_back({m.activations.rows, m.weights.rows, t, o, plan->results, bool(m.residual.rows)});
            plan->results += result_count(m);
            plan->t = std::max(plan->t, t);
            plan->o = std::max(plan->o, o);
            partials = std::max({partials, projection_scratch(m.activations), projection_scratch(m.weights),
                projection_scratch(m.rounded), projection_scratch(m.residual)});
        }
        if ((plan->t && !output.token_point) || (plan->o && !output.output_point) ||
            (plan->inner && !output.inner_point)) status = cudaErrorInvalidValue;
        const size_t t = size_t{1} << plan->t, o = size_t{1} << plan->o, inner = size_t{1} << plan->inner;
        const size_t work = std::max(lagrange_scratch(plan->t), lagrange_scratch(plan->o));
        Ext* memory{};
        if (status == cudaSuccess) status = cudaMalloc(&memory,
            sizeof(Ext) * (t + 2 * o + work + partials + 2 * count * inner + 2 + plan->mixing));
        plan->scratch = memory;
        if (status == cudaSuccess) {
            plan->rows = memory;
            plan->columns = plan->rows + t;
            plan->work = plan->columns + 2 * o;
            plan->partial = plan->work + work;
            plan->factors = plan->partial + partials;
            plan->claim = plan->factors + 2 * count * inner;
            plan->mix = plan->claim + 2;
            status = cudaMalloc(&plan->terms, count * sizeof(Term));
        }
        if (status == cudaSuccess) status = cudaMalloc(&plan->groups, count * sizeof(ResultGroup));
        if (status == cudaSuccess) status = cudaMemcpy(plan->groups, groups.data(),
            count * sizeof(ResultGroup), cudaMemcpyHostToDevice);
        if (status == cudaSuccess) {
            std::vector<Column> columns;
            for (unsigned j = 0; j < 2 * count; ++j) columns.push_back({nullptr, plan->factors + j * inner, {}});
            const ProductShape s{plan->inner, plan->inner, 2 * count, count};
            const auto bytes = product_workspace_bytes(s, columns.data());
            status = cudaMalloc(&plan->product_workspace, bytes);
            if (status == cudaSuccess) status = prepare_product(&plan->product, s,
                {columns.data(), plan->terms, nullptr, plan->claim, output.transcript},
                {output.proof + plan->results * 16, output.inner_point, output.factor_evaluations,
                 plan->claim + 1, output.valid}, plan->product_workspace, bytes);
        }
    } catch (const std::bad_alloc&) {
        status = cudaErrorMemoryAllocation;
    }
    if (status == cudaSuccess) *out = plan;
    else delete plan;
    return status;
}

cudaError_t record_projection(const ProjectionPlan* plan, cudaStream_t stream) {
    if (!plan) return cudaErrorInvalidValue;
    const auto& p = *plan;
    const auto count = unsigned(p.matrices.size());
    const size_t width = size_t{1} << p.inner;
    auto status = cudaSuccess;
    draw_axes<<<1, 32, 0, stream>>>(p.output, p.t, p.o, p.t ? akita_cuda::pooled_extension_words(p.t) : 0,
                                      p.o ? akita_cuda::pooled_extension_words(p.o) : 0);
    unsigned result = 0;
    for (unsigned i = 0; status == cudaSuccess && i < count; ++i) {
        const auto& m = p.matrices[i];
        status = record_lagrange(p.output.token_point, log_ceil(m.activations.rows), m.activations.rows,
                                 p.work, p.rows, stream);
        if (status == cudaSuccess)
            status = record_lagrange(p.output.output_point, log_ceil(m.weights.rows), m.weights.rows,
                                     p.work, p.columns, stream);
        if (status == cudaSuccess) status = record_project_axis(m.activations, p.rows, p.partial,
            p.factors + (2 * i) * width, width, stream);
        if (status == cudaSuccess) status = record_project_axis(m.weights, p.columns, p.partial,
            p.factors + (2 * i + 1) * width, width, stream);
        auto* temporary = p.columns + (size_t{1} << p.o);
        for (const auto matrix : {m.rounded, m.residual, m.remainder[0], m.remainder[1], m.remainder[2]}) {
            if (!matrix.rows || status != cudaSuccess) continue;
            status = record_project_axis(matrix, p.rows, p.partial, temporary, matrix.columns, stream);
            if (status == cudaSuccess)
                dot<<<1, threads, 0, stream>>>(temporary, p.columns, matrix.columns, p.output.result_evaluations + result++);
        }
    }
    if (status != cudaSuccess) return status;
    bind_results<<<1, 32, 0, stream>>>(p.output, p.results, p.mix, p.mixing,
        p.mixing ? akita_cuda::pooled_extension_words(p.mixing) : 0);
    compose<<<1, 32, 0, stream>>>(p.output, p.groups, count, p.mix, p.mixing, p.terms, p.claim);
    return record_product(p.product, stream);
}

void free_projection(ProjectionPlan* plan) { delete plan; }

} // namespace qwen_cuda

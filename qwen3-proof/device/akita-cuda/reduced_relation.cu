#include "reduced_relation.cuh"
#include "kernel_common.cuh"
#include "opening_layout.cuh"

#include <algorithm>
#include <memory>
#include <new>
#include <vector>

namespace akita_cuda {
namespace {

constexpr unsigned threads = 256;
constexpr Ext one{1, 0};

struct NativeColumns {
    CommitmentMatrix matrix;
    unsigned first_row, repetitions;
    Ext* output;
};

struct CompressionColumns {
    CommitmentMatrix matrix;
    LayoutSpan span;
    unsigned target, source, source_degree;
    size_t source_count;
};

struct ReducedBody {
    LayoutSpan z, e, t;
    unsigned da, db, dd, blocks, positions, weight;
    unsigned a_rows, a_planes, a_bits, e_planes, e_bits, t_planes, t_bits, z_planes;
    unsigned consistency, first_a;
    const FoldTerm* challenges;
    const Ext* positions_point;
    const Ext* block_weights;
    const EorRecords* eor;
    const uint2* slices;
};

unsigned grid(size_t n) {
    return unsigned(std::min<size_t>(4096, (n - 1) / threads + 1));
}

__device__ Ext scale(Ext value, uint64_t scalar) {
    return {reduce(wide(value.c0, scalar)), reduce(wide(value.c1, scalar))};
}

__device__ uint64_t gadget(unsigned exponent) {
    const unsigned limb = exponent >> 6;
    const uint64_t word = uint64_t{1} << (exponent & 63);
    return limb ? reduce({0, word}) : word;
}

__global__ void powers_and_rows(const WitnessBindingRecords* binding, unsigned degree, unsigned row_count,
                                unsigned row_bits, Ext* powers, Ext* rows) {
    if (!binding->success) return;
    __shared__ Ext squared[11];
    if (!threadIdx.x) {
        Ext x = binding->alpha;
        for (auto& value : squared) {
            value = x;
            x = square(x);
        }
    }
    __syncthreads();
    for (unsigned i = threadIdx.x; i <= degree; i += blockDim.x) {
        Ext value = one;
        for (unsigned e = i, k = 0; e; e >>= 1, ++k)
            if (e & 1) value = value * squared[k];
        powers[i] = value;
    }
    for (unsigned r = threadIdx.x; r < row_count; r += blockDim.x)
        rows[r] = eq_table(binding->tau1, row_bits, r);
}

__device__ Ext warp_sum(Ext x) {
    return {warp_field_sum(0xffffffff, x.c0), warp_field_sum(0xffffffff, x.c1)};
}

// Project each column through eq(tau1,row), then transpose multiplication by
// the projected polynomial modulo X^d+1. The affine prefix scan implements
// K[j+1] = alpha*K[j] - (alpha^d+1)*M[d-1-j].
__device__ Ext residue_column(CommitmentMatrix m, unsigned column, unsigned first_row,
                              const Ext* powers, const Ext* rows, Ext* scratch) {
    const unsigned j = threadIdx.x;
    Ext coefficient{};
    for (unsigned r = 0; r < m.rows; ++r)
        coefficient = coefficient + scale(rows[first_row + r], m.coefficients[(size_t(r) * m.columns + column) * m.degree + j]);
    scratch[j] = coefficient;
    __syncthreads();
    const Ext reversed = j ? scratch[m.degree - j] : Ext{};
    const Ext weighted = warp_sum(coefficient * powers[j]);
    __syncthreads();
    if (!(j & 31)) scratch[j / 32] = weighted;
    __syncthreads();
    if (!j) {
        coefficient = {};
        for (unsigned w = 0; w < m.degree / 32; ++w) coefficient = coefficient + scratch[w];
    }
    __syncthreads();
    coefficient = j ? (Ext{} - (one + powers[m.degree]) * reversed) : coefficient;
    for (unsigned window = 1; window < m.degree; window <<= 1) {
        scratch[j] = coefficient;
        __syncthreads();
        const Ext preceding = j >= window ? scratch[j - window] : Ext{};
        __syncthreads();
        if (j >= window) coefficient = coefficient + preceding * powers[window];
    }
    return coefficient;
}

__global__ void project_columns(NativeColumns plan, const Ext* powers, const Ext* rows,
                                 const WitnessBindingRecords* binding) {
    if (!binding->success) return;
    extern __shared__ Ext scratch[];
    const auto m = plan.matrix;
    const unsigned slice = blockIdx.x / m.columns, column = blockIdx.x % m.columns;
    const auto weight = residue_column(m, column, plan.first_row + slice * m.rows, powers, rows, scratch);
    plan.output[size_t(blockIdx.x) * m.degree + threadIdx.x] = weight;
}

__global__ void challenge_kernels(ReducedBody plan, const Ext* powers, Ext* output,
                                  const WitnessBindingRecords* binding) {
    if (!binding->success) return;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < size_t(plan.blocks) * plan.da;
         i += size_t(gridDim.x) * blockDim.x) {
        const auto* terms = plan.challenges + (i / plan.da) * plan.weight;
        const unsigned k = i % plan.da;
        Ext value{};
        for (unsigned j = 0; j < plan.weight; ++j) {
            const auto term = terms[j];
            const unsigned exponent = unsigned(term.position) + k;
            const bool wraps = exponent >= plan.da;
            Ext part = powers[wraps ? exponent - plan.da : exponent];
            if (term.coefficient == 2 || term.coefficient == -2) part = part + part;
            value = (term.coefficient < 0) != wraps ? value - part : value + part;
        }
        output[i] = value;
    }
}

__global__ void trace_functional(ReducedBody p, unsigned trace_row, unsigned row_bits, Ext* trace,
                                 Ext* opening_claim, WitnessBindingRecords* binding) {
    if (!binding->success) return;
    if (!p.eor->success) {
        if (!threadIdx.x) binding->success = 0;
        return;
    }
    const unsigned bits = __ffs(p.da) - 2;
    const unsigned quarter = p.da / 4;
    constexpr Ext half_generator{0, modulus / 2 + 1};
    const Ext trace_weight = eq_table(binding->tau1, row_bits, trace_row);
    const Ext scale = trace_weight * p.eor->factor;
    if (!threadIdx.x) *opening_claim = trace_weight * p.eor->final_claim;
    for (unsigned c = threadIdx.x; c < p.da; c += blockDim.x) {
        const unsigned i = c % quarter, stripe = c / quarter;
        const auto low = eq_table(p.eor->point, bits, i);
        const auto high = eq_table(p.eor->point, bits, i + quarter);
        // Invert psi in the two slots. The plus/minus pairs have a
        // factor 1/2 and multiply the Ext2 basis generator.
        const Ext value = stripe == 0 ? low : stripe == 2 ? high :
            (stripe == 1 ? low + high : high - low) * half_generator;
        trace[c] = value * scale;
    }
}

__global__ void scatter_body(ReducedBody p, const Ext* powers, const Ext* rows, const Ext* challenges,
                             const Ext* a, const Ext* b, const Ext* d, unsigned b_columns, const Ext* trace_weights,
                             Ext* weights,
                             const WitnessBindingRecords* binding) {
    if (!binding->success) return;
    const size_t total = p.z.length + p.e.length + p.t.length;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += size_t(gridDim.x) * blockDim.x) {
        if (i < p.z.length) {
            const unsigned c = i % p.da, fold = (i / p.da) % p.z_planes;
            const unsigned column = i / (p.da * p.z_planes);
            const unsigned plane = column % p.a_planes;
            const Ext w = p.positions_point[column / p.a_planes];
            const unsigned q = p.da / 4;
            const Ext shifted_left = powers[(c + q) & (p.da - 1)];
            const Ext shifted_right = powers[(c + 3 * q) & (p.da - 1)];
            const Ext rotated = c < q ? shifted_left - shifted_right :
                c < 3 * q ? shifted_left + shifted_right : shifted_right - shifted_left;
            const Ext positional = scale(powers[c], w.c0) + scale(rotated, w.c1);
            weights[p.z.offset + i] = Ext{} - scale(
                scale(positional * rows[p.consistency], gadget(plane * p.a_bits)) + a[size_t(column) * p.da + c],
                gadget(fold * p.e_bits));
            continue;
        }
        const size_t j = i - p.z.length;
        if (j < p.e.length) {
            const unsigned c = j % p.dd;
            const unsigned column = j / p.dd, digit = column % p.e_planes;
            const unsigned per_block = (p.da / p.dd) * p.e_planes;
            const unsigned block = column / per_block, subcolumn = (column % per_block) / p.e_planes;
            const unsigned native = subcolumn * p.dd + c;
            const auto relation = challenges[size_t(block) * p.da + native] * rows[p.consistency];
            const auto opening = trace_weights[native] * p.block_weights[block];
            weights[p.e.offset + j] = scale(relation + opening, gadget(digit * p.e_bits)) + d[j];
            continue;
        }
        const size_t t = j - p.e.length;
        const unsigned c = t % p.db, digit = (t / p.db) % p.t_planes;
        const unsigned tstride = (p.da / p.db) * p.t_planes;
        const unsigned local_row = (t / p.db) / tstride;
        const unsigned a_row = local_row % p.a_rows, block = local_row / p.a_rows;
        const unsigned subcolumn = (t / p.db) % tstride / p.t_planes;
        const auto slice = p.slices[block];
        const unsigned b_column = ((slice.y * p.a_rows + a_row) * tstride) + subcolumn * p.t_planes + digit;
        const auto setup = b[(size_t(slice.x) * b_columns + b_column) * p.db + c];
        weights[p.t.offset + t] = scale(challenges[size_t(block) * p.da + subcolumn * p.db + c]
            * rows[p.first_a + a_row], gadget(digit * p.t_bits)) + setup;
    }
}

__global__ void compression_columns(CompressionColumns plan, const Ext* powers, const Ext* rows,
                                     const WitnessBindingRecords* binding, Ext* weights) {
    if (!binding->success) return;
    extern __shared__ Ext scratch[];
    const auto m = plan.matrix;
    const Ext projected = residue_column(m, blockIdx.x, plan.target, powers, rows, scratch);
    const size_t i = size_t(blockIdx.x) * m.degree + threadIdx.x;
    Ext recomposed{};
    if (i < 64 * plan.source_count) {
        const size_t coefficient = i % plan.source_count;
        const auto row = plan.source + coefficient / plan.source_degree;
        recomposed = scale(rows[row] * powers[coefficient % plan.source_degree], uint64_t{1} << (i / plan.source_count));
    }
    weights[plan.span.offset + i] = projected - recomposed;
}

bool matrix_shape(CommitmentMatrix m, unsigned degree, unsigned rows, size_t columns) {
    return m.coefficients && m.degree == degree && m.rows == rows && m.columns == columns &&
        degree >= 32 && degree <= 1024 && !(degree & (degree - 1)) && columns && columns <= INT32_MAX;
}

} // namespace

struct ReducedRelationPlan {
    NativeColumns a{}, b{}, d{};
    ReducedBody body{};
    Ext* powers{}, *rows{}, *challenge{}, *weights{}, *trace{}, *opening_claim{};
    uint8_t* binary{};
    std::vector<uint32_t> binary_indices;
    uint2* slices{};
    unsigned row_count{}, row_bits{}, max_degree{};
    size_t length{};
    std::vector<uint2> host_slices;
    std::vector<CompressionColumns> compression;
};

cudaError_t prepare_reduced_relation(ReducedRelationPlan** out, const OpeningLevelLayout& level,
                                     ReducedRelationInput input, cudaStream_t stream) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    if (level.quotient_planes || level.groups.size() != 1 || !input.challenges || !input.position_weights || !input.block_weights || !input.eor ||
        (level.maps && (!input.outer_compression || !input.opening_compression)))
        return cudaErrorInvalidValue;
    const auto& g = level.groups.front();
    if (!matrix_shape(input.a, g.d_a, g.a_rows, size_t(g.positions) * g.a_planes)
        || !matrix_shape(input.b, g.d_b, g.b_rows, g.b_columns)
        || !matrix_shape(input.d, level.d_degree, level.d_rows, g.e.length / level.d_degree)
        || g.e_width != g.d_a || g.d_a % level.d_degree || !level.witness_digits)
        return cudaErrorInvalidValue;

    unsigned first_a = UINT32_MAX, first_b = UINT32_MAX, first_d = UINT32_MAX, consistency = UINT32_MAX;
    for (unsigned i = 0; i < level.rows.size(); ++i) {
        const auto& row = level.rows[i];
        if (row.kind == LayoutRowKind::Consistency) consistency = i;
        if (row.kind == LayoutRowKind::A) first_a = std::min(first_a, i);
        if (row.kind == LayoutRowKind::B) first_b = std::min(first_b, i);
        if (row.kind == LayoutRowKind::D) first_d = std::min(first_d, i);
    }
    if (consistency == UINT32_MAX || first_a == UINT32_MAX || first_b == UINT32_MAX || first_d == UINT32_MAX)
        return cudaErrorInvalidValue;

    std::unique_ptr<ReducedRelationPlan, decltype(&free_reduced_relation)> plan(
        new (std::nothrow) ReducedRelationPlan, free_reduced_relation);
    if (!plan) return cudaErrorMemoryAllocation;
    plan->body = {g.z, g.e, g.t, g.d_a, g.d_b, level.d_degree, g.blocks, g.positions, g.stream.pm1 + g.stream.pm2,
        g.a_rows, g.a_planes, g.a_bits, g.e_planes, g.e_bits, g.t_planes, g.t_bits, g.z_planes,
        consistency, first_a, input.challenges, input.position_weights, input.block_weights, input.eor, nullptr};
    plan->a = {input.a, first_a, 1, nullptr};
    plan->b = {input.b, first_b, unsigned(g.slices.size()), nullptr};
    plan->d = {input.d, first_d, 1, nullptr};
    plan->row_bits = level.tau1_bits;
    plan->row_count = unsigned(level.rows.size());
    plan->length = level.witness_digits;
    plan->max_degree = std::max({input.a.degree, input.b.degree, input.d.degree});
    try {
        plan->host_slices.resize(g.blocks);
        for (unsigned i = 0; i < g.slices.size(); ++i)
            for (unsigned block = g.slices[i].begin_block; block < g.slices[i].end_block; ++block)
                plan->host_slices[block] = {i, block - g.slices[i].begin_block};
        for (unsigned layer = 0; layer < level.maps; ++layer) {
            size_t start = level.witness_digits, end = 0;
            for (const auto& span : level.compression) {
                if (span.layer != layer) continue;
                start = std::min(start, span.span.offset);
                end = std::max(end, span.span.offset + span.span.length);
            }
            if (start >= end || end > level.witness_digits || end > UINT32_MAX ||
                (!plan->binary_indices.empty() && plan->binary_indices.back() >= start))
                return cudaErrorInvalidValue;
            for (size_t i = start; i < end; ++i)
                plan->binary_indices.push_back(uint32_t(i));
        }
        for (bool opening : {false, true}) {
            unsigned source_row = opening ? first_d : first_b;
            unsigned source_degree = opening ? level.d_degree : g.d_b;
            size_t source_count = opening ? size_t(level.d_rows) * source_degree :
                size_t(g.b_rows) * g.slices.size() * source_degree;
            unsigned next_layer = 0;
            for (const auto& span : level.compression) {
                if (span.opening != opening) continue;
                if (span.layer != next_layer++ || span.real_digits != 64 * source_count)
                    return cudaErrorInvalidValue;
                unsigned row = 0;
                for (; row < level.rows.size(); ++row)
                    if (level.rows[row].kind == (opening ? LayoutRowKind::H : LayoutRowKind::F) &&
                        level.rows[row].index == span.layer) break;
                if (row == level.rows.size()) return cudaErrorInvalidValue;
                const auto m = (opening ? input.opening_compression : input.outer_compression)[span.layer];
                if (!m.degree || span.span.length % m.degree ||
                    !matrix_shape(m, level.rows[row].width, 1, span.span.length / m.degree))
                    return cudaErrorInvalidValue;
                plan->compression.push_back({m, span.span, row, source_row, source_degree, source_count});
                plan->max_degree = std::max(plan->max_degree, m.degree);
                source_row = row;
                source_degree = m.degree;
                source_count = m.degree;
            }
        }
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }

    auto status = cudaMalloc(&plan->powers, (plan->max_degree + 1) * sizeof(Ext));
    if (status == cudaSuccess) status = cudaMalloc(&plan->rows, plan->row_count * sizeof(Ext));
    if (status == cudaSuccess) status = cudaMalloc(&plan->weights, plan->length * sizeof(Ext));
    if (status == cudaSuccess) status = cudaMalloc(&plan->trace, (g.d_a + 1) * sizeof(Ext));
    if (status == cudaSuccess) plan->opening_claim = plan->trace + g.d_a;
    if (status == cudaSuccess && !plan->binary_indices.empty()) {
        status = cudaMalloc(&plan->binary, plan->binary_indices.size());
        if (status == cudaSuccess) status = cudaMemsetAsync(plan->binary, 1, plan->binary_indices.size(), stream);
    }
    if (status == cudaSuccess) status = cudaMalloc(&plan->challenge, size_t(g.blocks) * g.d_a * sizeof(Ext));
    if (status == cudaSuccess) status = cudaMalloc(&plan->slices, g.blocks * sizeof(uint2));
    if (status == cudaSuccess) status = cudaMemcpyAsync(plan->slices, plan->host_slices.data(),
        g.blocks * sizeof(uint2), cudaMemcpyHostToDevice, stream);
    plan->body.slices = plan->slices;
    for (auto* entry : {&plan->a, &plan->b, &plan->d})
        if (status == cudaSuccess) status = cudaMalloc(&entry->output,
            size_t(entry->matrix.degree) * entry->matrix.columns * entry->repetitions * sizeof(Ext));
    if (status == cudaSuccess) *out = plan.release();
    return status;
}

cudaError_t record_reduced_relation(const ReducedRelationPlan* plan, WitnessBindingRecords* binding, cudaStream_t stream) {
    if (!plan || !binding) return cudaErrorInvalidValue;
    auto status = cudaMemsetAsync(plan->weights, 0, plan->length * sizeof(Ext), stream);
    if (status != cudaSuccess) return status;
    trace_functional<<<1, threads, 0, stream>>>(plan->body, plan->row_count, plan->row_bits,
        plan->trace, plan->opening_claim, binding);
    powers_and_rows<<<1, threads, 0, stream>>>(binding, plan->max_degree, plan->row_count, plan->row_bits,
        plan->powers, plan->rows);
    for (const auto* output : {&plan->a, &plan->b, &plan->d}) {
        const auto m = output->matrix;
        project_columns<<<m.columns * output->repetitions, m.degree, m.degree * sizeof(Ext), stream>>>(
            *output, plan->powers, plan->rows, binding);
    }
    const auto p = plan->body;
    challenge_kernels<<<grid(size_t(p.blocks) * p.da), threads, 0, stream>>>(p, plan->powers, plan->challenge, binding);
    scatter_body<<<grid(p.z.length + p.e.length + p.t.length), threads, 0, stream>>>(p, plan->powers, plan->rows,
        plan->challenge, plan->a.output, plan->b.output, plan->d.output, plan->b.matrix.columns, plan->trace, plan->weights, binding);
    for (auto row : plan->compression) {
        const auto m = row.matrix;
        compression_columns<<<m.columns, m.degree, m.degree * sizeof(Ext), stream>>>(row, plan->powers,
            plan->rows, binding, plan->weights);
    }
    return cudaGetLastError();
}

void bind_reduced_relation(const ReducedRelationPlan* plan, Stage2Relation& relation) {
    if (!plan) return;
    relation = {relation.relation_claim, plan->opening_claim};
    relation.linear_weight = plan->weights;
    relation.linear_weight_live = plan->length;
    if (!plan->binary_indices.empty()) {
        relation.sparse_indices = plan->binary_indices.data();
        relation.sparse_count = plan->binary_indices.size();
        relation.binary_support = plan->binary;
    }
}

void free_reduced_relation(ReducedRelationPlan* plan) {
    if (!plan) return;
    cudaFree(plan->powers);
    cudaFree(plan->rows);
    cudaFree(plan->challenge);
    cudaFree(plan->weights);
    cudaFree(plan->trace);
    cudaFree(plan->binary);
    cudaFree(plan->slices);
    cudaFree(plan->a.output);
    cudaFree(plan->b.output);
    cudaFree(plan->d.output);
    delete plan;
}

} // namespace akita_cuda

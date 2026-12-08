#include "lifted_relation.cuh"
#include "kernel_common.cuh"
#include "opening_layout.cuh"

#include <algorithm>
#include <memory>
#include <new>
#include <vector>

namespace akita_cuda {
namespace {

constexpr unsigned threads = 128;

struct Columns {
    CommitmentMatrix matrix;
    unsigned first_row, repetitions;
    Ext* projected{};
};

struct LiftedGroup {
    Columns a, b, d;
    const FoldTerm* terms;
    size_t z, e, t, z_lanes, e_lanes, t_lanes;
    unsigned consistency, blocks, weight, subring, z_planes, e_planes, t_planes, e_bits, t_bits;
    uint2* slices{};
    Ext* challenges{};
    PackingWeights packing;
    unsigned index, positions, inner_planes, inner_bits, source;
    uint32_t z_term{}, e_term{};
};

struct Compression {
    Columns columns;
    LayoutSpan digits, quotient;
    unsigned source_row, source_degree;
    size_t source_count;
    size_t digit_base{}, quotient_base{};
};

struct QuotientRow {
    size_t offset;
    unsigned row, degree, planes;
};

__device__ Ext power(Ext base, unsigned index) {
    Ext result{1, 0};
    for (; index; index >>= 1) {
        if (index & 1) result = result * base;
        base = square(base);
    }
    return result;
}

__device__ Ext base_scale(Ext a, uint64_t b) {
    return {reduce(wide(a.c0, b)), reduce(wide(a.c1, b))};
}

__device__ uint64_t gadget(unsigned exponent) {
    const uint64_t word = uint64_t{1} << (exponent & 63);
    return exponent < 64 ? word : reduce({0, word});
}

unsigned grid(size_t size) {
    return unsigned(std::min<size_t>(4096, (size - 1) / threads + 1));
}

__global__ void factors(LiftedRelationInput input, unsigned groups, unsigned trace_row,
                         unsigned row_bits, unsigned max_degree, Ext* powers, Ext* rows,
                         Ext* opening, const WitnessBindingRecords* binding) {
    if (!binding->success) return;
    if (!threadIdx.x) {
        Ext claim{};
        for (unsigned i = 0; i < groups; ++i)
            claim = claim + input.openings[i] * (input.coefficients ? input.coefficients[i] : Ext{1, 0});
        *opening = claim * eq_table(binding->tau1, row_bits, trace_row);
    }
    for (unsigned i = threadIdx.x; i <= max_degree; i += blockDim.x)
        powers[i] = power(binding->alpha, i);
    for (unsigned i = threadIdx.x; i <= trace_row; i += blockDim.x)
        rows[i] = eq_table(binding->tau1, row_bits, i);
}

template<bool SingleRow>
__global__ void project_columns(Columns c, const Ext* powers, const Ext* rows,
                                 const WitnessBindingRecords* binding) {
    if (!binding->success) return;
    const auto m = c.matrix;
    __shared__ Ext partial[threads / 32];
    const unsigned count = SingleRow ? m.columns : m.columns * c.repetitions;
    for (unsigned i = blockIdx.x; i < count; i += gridDim.x) {
        const unsigned slice = SingleRow ? 0 : i / m.columns;
        const unsigned col = SingleRow ? i : i % m.columns;
        Ext total{};
        for (unsigned r = 0; r < (SingleRow ? 1 : m.rows); ++r) {
            DotProduct c0{}, c1{};
            const auto* polynomial = m.coefficients + (size_t(r) * m.columns + col) * m.degree;
            for (unsigned k = threadIdx.x; k < m.degree; k += blockDim.x) {
                c0.accumulate(powers[k].c0, polynomial[k]);
                c1.accumulate(powers[k].c1, polynomial[k]);
            }
            if constexpr (SingleRow) total = {c0.value(), c1.value()};
            else total = total + Ext{c0.value(), c1.value()} * rows[c.first_row + slice * m.rows + r];
        }
        total = {warp_field_sum(0xffffffff, total.c0), warp_field_sum(0xffffffff, total.c1)};
        if (!(threadIdx.x & 31)) partial[threadIdx.x / 32] = total;
        __syncthreads();
        if (!threadIdx.x) {
            Ext sum{};
            for (const auto& item : partial) sum = sum + item;
            if constexpr (SingleRow) {
                // The matrix and alpha are shared across slices. Only the row weight changes.
                for (unsigned j = 0; j < c.repetitions; ++j)
                    c.projected[size_t(j) * m.columns + col] = sum * rows[c.first_row + j];
            } else {
                c.projected[i] = sum;
            }
        }
        __syncthreads();
    }
}

void record_columns(Columns c, const Ext* powers, const Ext* rows,
                    const WitnessBindingRecords* binding, cudaStream_t stream) {
    if (c.matrix.rows == 1)
        project_columns<true><<<std::min(4096u, c.matrix.columns), threads, 0, stream>>>(c, powers, rows, binding);
    else
        project_columns<false><<<std::min(4096u, c.matrix.columns * c.repetitions), threads, 0, stream>>>(
            c, powers, rows, binding);
}

__global__ void evaluate_challenges(LiftedGroup g, const Ext* powers, const WitnessBindingRecords* binding) {
    if (!binding->success) return;
    for (unsigned b = blockIdx.x * blockDim.x + threadIdx.x; b < g.blocks; b += gridDim.x * blockDim.x) {
        Ext value{}, native{};
        for (unsigned j = 0; j < g.weight; ++j) {
            const auto term = g.terms[size_t(b) * g.weight + j];
            // Ambient subring embedding maps X^k to X^(k * D_A / s).
            const auto x = powers[term.position / (g.a.matrix.degree / g.subring)];
            const auto term_value = term.coefficient == 2 || term.coefficient == -2 ? x + x : x;
            value = term.coefficient > 0 ? value + term_value : value - term_value;
            const auto a = powers[term.position];
            const auto a_term = term.coefficient == 2 || term.coefficient == -2 ? a + a : a;
            native = term.coefficient > 0 ? native + a_term : native - a_term;
        }
        g.challenges[b] = value;
        g.challenges[g.blocks + b] = native;
    }
}

__global__ void opening_sources(LiftedGroup g, const Ext* powers, Ext* output,
                                const WitnessBindingRecords* binding) {
    if (!binding->success) return;
    const unsigned stride = g.a.matrix.degree / g.subring;
    const size_t z = size_t(g.a.matrix.degree) * g.positions;
    const size_t size = z + 2 * g.subring;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < size;
         i += size_t(gridDim.x) * blockDim.x) {
        if (i < z) {
            const unsigned k = i % g.a.matrix.degree, pos = i / g.a.matrix.degree;
            output[g.source + i] = powers[k / stride] * g.packing.positions[size_t(pos) * stride + k % stride];
        } else {
            const unsigned j = i - z;
            const auto basis = j < g.subring ? Ext{1, 0} : Ext{0, 1};
            output[g.source + i] = g.packing.tail[j % g.subring] * basis;
        }
    }
}

__global__ void scatter(LiftedGroup g, unsigned width, const Ext* powers, const Ext* rows, Ext* output,
                        TraceTerm* trace, const Ext* coefficients, unsigned trace_row,
                        const WitnessBindingRecords* binding) {
    if (!binding->success) return;
    const unsigned a_lanes = g.a.matrix.degree / width;
    const unsigned b_lanes = g.b.matrix.degree / width;
    const unsigned d_lanes = g.d.matrix.degree / width;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < g.z_lanes + g.e_lanes + g.t_lanes; i += size_t(gridDim.x) * blockDim.x) {
        if (i < g.z_lanes) {
            const unsigned ring = i / a_lanes, digit = ring % g.z_planes;
            const auto value = g.a.projected[ring / g.z_planes] * powers[(i % a_lanes) * width];
            output[g.z + i] = Ext{} - base_scale(value, gadget(digit * g.e_bits));
            // For the production shapes a common coefficient lane can span
            // several low-index coordinates. Its per-position source is laid
            // out below; the constraint scalar is shared by that source.
            const unsigned pos = ring / (g.z_planes * g.inner_planes);
            const unsigned inner = ring / g.z_planes % g.inner_planes;
            const unsigned source = g.source / width + pos * a_lanes + i % a_lanes;
            const auto scale = base_scale(rows[g.consistency], gadget(digit * g.e_bits + inner * g.inner_bits));
            trace[g.z_term + i] = {source, Ext{} - scale};
            continue;
        }
        const size_t j = i - g.z_lanes;
        if (j < g.e_lanes) {
            const unsigned column = j / d_lanes, digit = column % g.e_planes;
            const unsigned subcols = 2 * g.subring / g.d.matrix.degree;
            const unsigned block = column / (g.e_planes * subcols);
            const unsigned subcol = (column / g.e_planes) % subcols;
            const unsigned ambient = subcol * g.d.matrix.degree + (j % d_lanes) * width;
            const auto basis = ambient < g.subring ? Ext{1, 0} : Ext{0, 1};
            const auto constraint = g.challenges[block] * rows[g.consistency] * basis * powers[ambient % g.subring];
            output[g.e + j] = g.d.projected[column] * powers[(j % d_lanes) * width] +
                base_scale(constraint, gadget(digit * g.e_bits));
            const auto claim_coefficient = coefficients ? coefficients[g.index] : Ext{1, 0};
            const auto claim_weight = rows[trace_row];
            const auto scalar = base_scale(claim_weight * claim_coefficient * g.packing.blocks[block], gadget(digit * g.e_bits));
            trace[g.e_term + j] = {(g.source + g.a.matrix.degree * g.positions) / width + ambient / width, scalar};
            continue;
        }
        const size_t k = j - g.e_lanes;
        const unsigned ring = k / b_lanes, digit = ring % g.t_planes;
        const unsigned subcols = g.a.matrix.degree / g.b.matrix.degree;
        const unsigned per_block = g.a.matrix.rows * subcols * g.t_planes;
        const unsigned block = ring / per_block, a_row = (ring % per_block) / (subcols * g.t_planes);
        const unsigned subcol = (ring / g.t_planes) % subcols;
        const auto slice = g.slices[block];
        const unsigned col = slice.y * per_block + ring % per_block;
        const unsigned native = subcol * g.b.matrix.degree + (k % b_lanes) * width;
        const auto constraint = g.challenges[g.blocks + block] * rows[g.a.first_row + a_row] * powers[native];
        output[g.t + k] = g.b.projected[size_t(slice.x) * g.b.matrix.columns + col] * powers[(k % b_lanes) * width] +
            base_scale(constraint, gadget(digit * g.t_bits));
    }
}

__global__ void quotient_lanes(const QuotientRow* rows, unsigned width, unsigned digits, unsigned basis_bits,
                               const Ext* powers, const Ext* equality, Ext* output, const WitnessBindingRecords* binding) {
    if (!binding->success) return;
    const auto row = rows[blockIdx.x];
    const unsigned lanes = row.degree / width;
    const unsigned per_digit = lanes * row.planes;
    __shared__ Ext scale;
    if (!threadIdx.x)
        scale = Ext{} - equality[row.row] * (Ext{1, 0} + powers[row.degree]);
    __syncthreads();
    for (unsigned i = threadIdx.x; i < digits * per_digit; i += blockDim.x) {
        const unsigned exponent = (i / per_digit) * basis_bits;
        const auto coordinate = powers[(i % lanes) * width];
        const auto basis = i % per_digit < lanes ? Ext{1, 0} : Ext{0, 1};
        output[row.offset + i] = base_scale(scale * coordinate, gadget(exponent)) * basis;
    }
}

__global__ void compression_weights(Compression p, unsigned basis_bits, const Ext* powers,
                                    const Ext* rows, Ext* weights, const WitnessBindingRecords* binding) {
    if (!binding->success) return;
    const unsigned degree = p.columns.matrix.degree;
    const Ext quotient_scale = Ext{} - rows[p.columns.first_row] * (Ext{1, 0} + powers[degree]);
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < p.digits.length + p.quotient.length;
         i += size_t(gridDim.x) * blockDim.x) {
        if (i < p.digits.length) {
            const auto coefficient = i % p.source_count;
            const auto bit = i / p.source_count;
            const auto recomposed = bit < 64 ? base_scale(powers[coefficient % p.source_degree]
                * rows[p.source_row + coefficient / p.source_degree], uint64_t{1} << bit) : Ext{};
            weights[p.digit_base + i] = p.columns.projected[i / degree] * powers[i % degree] - recomposed;
        } else {
            const size_t j = i - p.digits.length;
            weights[p.quotient_base + j] = base_scale(quotient_scale * powers[j % degree], gadget((j / degree) * basis_bits));
        }
    }
}

} // namespace

struct LiftedRelationPlan {
    LiftedRelationInput input;
    unsigned groups, trace_row, row_bits, width, digits, basis_bits;
    Ext* factors{}, *equality{};
    QuotientRow* rows{};
    unsigned max_degree{}, source_count{};
    uint32_t* offsets{};
    Ext* sources{};
    TraceTerm* terms{};
    Ext* compression_weights{};
    uint8_t* binary{};
    std::vector<uint32_t> indices;
    std::vector<uint8_t> binary_flags;
    std::vector<Compression> compression;
    std::vector<uint32_t> host_offsets;
    std::vector<QuotientRow> descriptors;
    std::vector<LiftedGroup> projections;
    std::vector<std::vector<uint2>> locations;
};

cudaError_t prepare_lifted_relation(LiftedRelationPlan** out, const OpeningLevelLayout& level,
                                    LiftedRelationInput input, cudaStream_t stream) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    if (!input.openings || !input.lanes || !input.groups || level.groups.empty() || !level.d_degree || !level.witness_digits ||
        (level.maps && !input.opening_compression) ||
        (level.groups.size() > 1 && !input.coefficients) || !level.quotient_planes ||
        !level.range_basis_bits || (level.quotient_planes - 1) > 127 / level.range_basis_bits ||
        level.coefficient_bits > 11 || level.variables < level.coefficient_bits || level.variables > 32 ||
        level.tau1_bits > 32 || level.rows.size() >= (uint64_t{1} << level.tau1_bits) ||
        input.lane_count != (size_t{1} << (level.variables - level.coefficient_bits)))
        return cudaErrorInvalidValue;
    const unsigned width = 1u << level.coefficient_bits;
    std::unique_ptr<LiftedRelationPlan, decltype(&free_lifted_relation)> plan(
        new (std::nothrow) LiftedRelationPlan{},
        free_lifted_relation);
    if (!plan) return cudaErrorMemoryAllocation;
    plan->input = input;
    plan->groups = unsigned(level.groups.size());
    plan->trace_row = unsigned(level.rows.size());
    plan->row_bits = level.tau1_bits;
    plan->width = width;
    plan->digits = level.quotient_planes;
    plan->basis_bits = level.range_basis_bits;
    try {
        plan->projections.resize(plan->groups);
        plan->locations.resize(plan->groups);
        const auto check_matrix = [](CommitmentMatrix m, unsigned n, unsigned r, size_t c) {
            return m.coefficients && n && r && c && c <= INT32_MAX && m.degree == n && m.rows == r && m.columns == c;
        };
        for (unsigned i = 0; i < plan->groups; ++i) {
            const auto& g = level.groups[i];
            const auto& m = input.groups[i];
            const auto per = [](LayoutSpan span, unsigned w) { return span.offset % w == 0 && span.length % w == 0; };
            if (!m.challenges || !g.stream.degree || !(g.stream.pm1 + g.stream.pm2) ||
                !g.d_a || !g.d_b || g.d_a % g.d_b || g.d_a % g.stream.degree ||
                g.e_width != 2 * g.stream.degree || g.e_width % level.d_degree ||
                g.d_a % width || g.d_b % width || level.d_degree % width || g.stream.degree % width ||
                !g.z_planes || !g.e_planes || !g.t_planes || !g.z.length || !g.e.length || !g.t.length ||
                !per(g.z, width) || !per(g.e, width) || !per(g.t, width) ||
                !m.packing || (level.maps && !m.compression) || !check_matrix(m.a, g.d_a, g.a_rows, size_t(g.positions) * g.a_planes) ||
                !check_matrix(m.b, g.d_b, g.b_rows, g.b_columns) ||
                !check_matrix(m.d, level.d_degree, level.d_rows, g.e.length / level.d_degree))
                return cudaErrorInvalidValue;
            unsigned a = UINT32_MAX, b = UINT32_MAX, d = UINT32_MAX, consistency = UINT32_MAX;
            for (unsigned r = 0; r < level.rows.size(); ++r) {
                const auto& row = level.rows[r];
                if (row.kind == LayoutRowKind::D) d = std::min(d, r);
                if (row.group != i) continue;
                if (row.kind == LayoutRowKind::A) a = std::min(a, r);
                if (row.kind == LayoutRowKind::B) b = std::min(b, r);
                if (row.kind == LayoutRowKind::Consistency) consistency = r;
            }
            if (a == UINT32_MAX || b == UINT32_MAX || d == UINT32_MAX || consistency == UINT32_MAX)
                return cudaErrorInvalidValue;
            plan->projections[i] = {
                {m.a, a, 1}, {m.b, b, unsigned(g.slices.size())}, {m.d, d, 1}, m.challenges,
                g.z.offset / width, g.e.offset / width, g.t.offset / width,
                g.z.length / width, g.e.length / width, g.t.length / width,
                consistency, g.blocks, g.stream.pm1 + g.stream.pm2, g.stream.degree,
                g.z_planes, g.e_planes, g.t_planes, g.e_bits, g.t_bits, nullptr, nullptr,
                packing_weights(m.packing), i, g.positions, g.a_planes, g.a_bits, plan->source_count};
            const size_t group_sources = size_t(g.d_a) * g.positions + 2 * g.stream.degree;
            if (group_sources > UINT32_MAX - plan->source_count) return cudaErrorInvalidValue;
            plan->source_count += unsigned(group_sources);
            auto& locations = plan->locations[i];
            locations.resize(g.blocks);
            for (unsigned j = 0; j < g.slices.size(); ++j)
                for (unsigned block = g.slices[j].begin_block; block < g.slices[j].end_block; ++block)
                    locations[block] = {j, block - g.slices[j].begin_block};
            plan->max_degree = std::max({plan->max_degree, m.a.degree, m.b.degree, m.d.degree});
        }
        for (const auto& span : level.compression) {
            unsigned row = 0;
            for (; row < level.rows.size(); ++row) {
                const auto& candidate = level.rows[row];
                if (candidate.index == span.layer &&
                    ((span.opening && candidate.kind == LayoutRowKind::H) ||
                    (!span.opening && candidate.kind == LayoutRowKind::F && candidate.group == span.group))) break;
            }
            if (row == level.rows.size()) return cudaErrorInvalidValue;
            const auto& target = level.rows[row];
            unsigned source_row, source_degree;
            size_t source_count;
            if (!span.layer) {
                const auto& g = plan->projections[span.group];
                const auto& source = span.opening ? g.d : g.b;
                source_row = source.first_row;
                source_degree = source.matrix.degree;
                source_count = size_t(source_degree) * source.matrix.rows * source.repetitions;
            } else {
                const auto parent_kind = span.opening ? LayoutRowKind::H : LayoutRowKind::F;
                source_row = 0;
                for (; source_row < level.rows.size(); ++source_row) {
                    const auto& candidate = level.rows[source_row];
                    if (candidate.index + 1 == span.layer && candidate.kind == parent_kind &&
                        (span.opening || candidate.group == span.group)) break;
                }
                if (source_row == level.rows.size()) return cudaErrorInvalidValue;
                source_count = source_degree = level.rows[source_row].width;
            }
            const auto m = (span.opening ? input.opening_compression : input.groups[span.group].compression)[span.layer];
            if (!m.degree || span.span.length % m.degree || span.real_digits != 64 * source_count ||
                target.quotient.length != size_t(m.degree) * level.quotient_planes ||
                !check_matrix(m, target.width, 1, span.span.length / m.degree))
                return cudaErrorInvalidValue;
            plan->compression.push_back({{m, row, 1}, span.span, target.quotient, source_row, source_degree, source_count});
            plan->max_degree = std::max(plan->max_degree, m.degree);
        }
        struct CompressionSpan { LayoutSpan span; bool binary; size_t* start; };
        std::vector<CompressionSpan> compression_spans;
        for (auto& c : plan->compression) {
            compression_spans.push_back({c.digits, true, &c.digit_base});
            compression_spans.push_back({c.quotient, false, &c.quotient_base});
        }
        std::sort(compression_spans.begin(), compression_spans.end(),
            [](auto a, auto b) { return a.span.offset < b.span.offset; });
        size_t tail = 0;
        for (const auto& c : compression_spans) {
            const auto span = c.span;
            if (span.offset < tail || span.offset > level.witness_digits ||
                span.length > level.witness_digits - span.offset || span.offset + span.length > UINT32_MAX)
                return cudaErrorInvalidValue;
            *c.start = plan->indices.size();
            tail = span.offset + span.length;
            for (size_t i = span.offset; i < tail; ++i) {
                plan->indices.push_back(uint32_t(i));
                plan->binary_flags.push_back(c.binary);
            }
        }
        struct TraceSpan { size_t start, length; uint32_t* term; };
        std::vector<TraceSpan> spans;
        for (auto& g : plan->projections) {
            spans.push_back({g.z, g.z_lanes, &g.z_term});
            spans.push_back({g.e, g.e_lanes, &g.e_term});
        }
        std::sort(spans.begin(), spans.end(), [](auto a, auto b) { return a.start < b.start; });
        const size_t live = (level.witness_digits - 1) / width + 1;
        if (live > UINT32_MAX) return cudaErrorInvalidValue;
        plan->host_offsets.resize(live + 1);
        size_t at = 0;
        uint32_t next = 0;
        for (const auto& span : spans) {
            if (span.start < at || span.start > live || span.length > live - span.start ||
                span.length > UINT32_MAX - next) return cudaErrorInvalidValue;
            std::fill(plan->host_offsets.begin() + at, plan->host_offsets.begin() + span.start, next);
            *span.term = next;
            at = span.start;
            const size_t end = at + span.length;
            while (at < end) plan->host_offsets[at++] = next++;
        }
        std::fill(plan->host_offsets.begin() + at, plan->host_offsets.end(), next);
        for (unsigned i = 0; i < level.rows.size(); ++i) {
            const auto& row = level.rows[i];
            // Compression equations use a separate sparse Stage 2 linear table.
            if (row.kind == LayoutRowKind::F || row.kind == LayoutRowKind::H) continue;
            const bool consistency = row.kind == LayoutRowKind::Consistency;
            if (row.group >= level.groups.size()) return cudaErrorInvalidValue;
            const unsigned planes = consistency ? 2 : 1;
            const unsigned degree = consistency ? level.groups[row.group].stream.degree : row.width;
            if (degree < width || degree > 2048 || (degree & (degree - 1)) ||
                size_t(degree) * planes != row.width || row.quotient.offset % width ||
                row.quotient.length != size_t(row.width) * level.quotient_planes ||
                row.quotient.offset / width > input.lane_count ||
                row.quotient.length / width > input.lane_count - row.quotient.offset / width)
                return cudaErrorInvalidValue;
            plan->descriptors.push_back({row.quotient.offset / width, i, degree, planes});
            plan->max_degree = std::max(plan->max_degree, degree);
        }
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
    if (plan->descriptors.empty()) return cudaErrorInvalidValue;

    const size_t bytes = plan->descriptors.size() * sizeof(QuotientRow);
    auto status = cudaMalloc(&plan->factors, (plan->max_degree + 2) * sizeof(Ext));
    if (status == cudaSuccess) status = cudaMalloc(&plan->equality, (level.rows.size() + 1) * sizeof(Ext));
    const size_t offset_bytes = plan->host_offsets.size() * sizeof(uint32_t);
    if (status == cudaSuccess) status = cudaMalloc(&plan->offsets, offset_bytes);
    if (status == cudaSuccess) status = cudaMemcpyAsync(plan->offsets, plan->host_offsets.data(), offset_bytes,
        cudaMemcpyHostToDevice, stream);
    if (status == cudaSuccess) status = cudaMalloc(&plan->sources, size_t(plan->source_count) * sizeof(Ext));
    if (status == cudaSuccess) status = cudaMalloc(&plan->terms, size_t(plan->host_offsets.back()) * sizeof(TraceTerm));
    if (status == cudaSuccess && !plan->indices.empty()) {
        status = cudaMalloc(&plan->compression_weights, plan->indices.size() * sizeof(Ext));
        if (status == cudaSuccess) status = cudaMalloc(&plan->binary, plan->indices.size());
        if (status == cudaSuccess) status = cudaMemcpyAsync(plan->binary, plan->binary_flags.data(),
            plan->indices.size(), cudaMemcpyHostToDevice, stream);
        for (auto& c : plan->compression) {
            if (status != cudaSuccess) break;
            status = cudaMalloc(&c.columns.projected, size_t(c.columns.matrix.columns) * sizeof(Ext));
        }
    }
    for (unsigned i = 0; status == cudaSuccess && i < plan->groups; ++i) {
        auto& g = plan->projections[i];
        uint2* slices{};
        const size_t location_bytes = g.blocks * sizeof(uint2);
        status = cudaMalloc(&slices, location_bytes);
        g.slices = slices;
        if (status == cudaSuccess) status = cudaMemcpyAsync(slices, plan->locations[i].data(), location_bytes,
            cudaMemcpyHostToDevice, stream);
        if (status == cudaSuccess) status = cudaMalloc(&g.challenges, size_t{2} * g.blocks * sizeof(Ext));
        for (auto* c : {&g.a, &g.b, &g.d})
            if (status == cudaSuccess)
                status = cudaMalloc(&c->projected, size_t(c->matrix.columns) * c->repetitions * sizeof(Ext));
    }
    if (status == cudaSuccess) status = cudaMalloc(&plan->rows, bytes);
    if (status == cudaSuccess) status = cudaMemcpyAsync(plan->rows, plan->descriptors.data(),
        bytes, cudaMemcpyHostToDevice, stream);
    if (status == cudaSuccess) *out = plan.release();
    return status;
}

void bind_lifted_relation(const LiftedRelationPlan* plan, Stage2Relation& relation) {
    if (!plan) return;
    relation.coefficients = plan->factors;
    relation.lanes = plan->input.lanes;
    relation.opening_claim = plan->factors + plan->max_degree + 1;
    relation.trace = {plan->sources, plan->offsets, plan->terms, plan->source_count / plan->width,
        unsigned(plan->host_offsets.size() - 1), unsigned(__builtin_ctz(plan->width))};
    if (!plan->indices.empty()) {
        relation.sparse_indices = plan->indices.data();
        relation.sparse_count = plan->indices.size();
        relation.sparse_linear = plan->compression_weights;
        relation.binary_support = plan->binary;
    }
}

cudaError_t record_lifted_relation(const LiftedRelationPlan* plan, const WitnessBindingRecords* binding,
                                   cudaStream_t stream) {
    if (!plan || !binding) return cudaErrorInvalidValue;
    auto status = cudaMemsetAsync(plan->input.lanes, 0, plan->input.lane_count * sizeof(Ext), stream);
    if (status != cudaSuccess) return status;
    factors<<<1, threads, 0, stream>>>(plan->input, plan->groups, plan->trace_row, plan->row_bits, plan->max_degree,
        plan->factors, plan->equality, plan->factors + plan->max_degree + 1, binding);
    for (const auto& g : plan->projections) {
        for (const auto* c : {&g.a, &g.b, &g.d})
            record_columns(*c, plan->factors, plan->equality, binding, stream);
        evaluate_challenges<<<grid(g.blocks), threads, 0, stream>>>(g, plan->factors, binding);
        opening_sources<<<grid(size_t(g.positions) * g.a.matrix.degree + 2 * g.subring), threads, 0, stream>>>(
            g, plan->factors, plan->sources, binding);
        scatter<<<grid(g.z_lanes + g.e_lanes + g.t_lanes), threads, 0, stream>>>(
            g, plan->width, plan->factors, plan->equality, plan->input.lanes, plan->terms, plan->input.coefficients,
            plan->trace_row, binding);
    }
    for (const auto& c : plan->compression) {
        record_columns(c.columns, plan->factors, plan->equality, binding, stream);
        compression_weights<<<grid(c.digits.length + c.quotient.length), threads, 0, stream>>>(
            c, plan->basis_bits, plan->factors, plan->equality, plan->compression_weights, binding);
    }
    quotient_lanes<<<unsigned(plan->descriptors.size()), threads, 0, stream>>>(plan->rows, plan->width, plan->digits,
        plan->basis_bits, plan->factors, plan->equality, plan->input.lanes, binding);
    return cudaGetLastError();
}

void free_lifted_relation(LiftedRelationPlan* plan) {
    if (!plan) return;
    for (const auto& g : plan->projections) {
        cudaFree(g.a.projected);
        cudaFree(g.b.projected);
        cudaFree(g.d.projected);
        cudaFree(g.challenges);
        cudaFree(g.slices);
    }
    for (const auto& c : plan->compression) cudaFree(c.columns.projected);
    cudaFree(plan->compression_weights);
    cudaFree(plan->binary);
    cudaFree(plan->offsets);
    cudaFree(plan->terms);
    cudaFree(plan->sources);
    cudaFree(plan->equality);
    cudaFree(plan->rows);
    cudaFree(plan->factors);
    delete plan;
}

} // namespace akita_cuda

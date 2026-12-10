#include "dense_opening.cuh"
#include "commitment_math.cuh"

#include <algorithm>
#include <memory>
#include <new>

namespace akita_cuda {
namespace {

struct Group {
    CommitmentMatrix a{}, b{}, d{};
    std::vector<CommitmentCompression> maps;
    std::vector<CommitmentMatrix> compression;
    CommitmentPlan* commitment{};
    PackingPlan* packing{};
    InnerQuotientPlan* inner_quotient{};
    unsigned* packed_success{};
};

struct Fold {
    std::vector<Group> groups;
    std::vector<GroupMaterial> material;
    std::vector<FoldSearchGroup> search;
    std::vector<FoldSearchResponse> responses;
    std::vector<LiftedGroupInput> lifted;
    std::vector<PackingPlan const*> packing;
    std::vector<RecursivePackingProduct> packing_products;
    std::vector<RecursiveInnerProduct> inner_products;
    std::vector<CommitmentCompression> maps;
    std::vector<CommitmentMatrix> compression;
    OpeningMaterialPlan* opening{};
    EorPlan* eor{};
};

unsigned log2_exact(size_t n) { return unsigned(__builtin_ctzll(n)); }

CommitmentMatrix matrix(const OpeningInput& in, unsigned degree, unsigned rows, size_t columns) {
    if (!degree || !rows || !columns || columns > UINT32_MAX ||
        columns > in.setup_fields / degree / rows) return {};
    return {degree, rows, unsigned(columns), in.shared_matrix};
}

cudaError_t compression_matrices(const OpeningLevelLayout& level, const OpeningInput& input,
                                 bool opening, unsigned group, std::vector<CommitmentCompression>& maps,
                                 std::vector<CommitmentMatrix>& matrices) {
    for (const auto& span : level.compression) {
        if (span.opening != opening || (!opening && span.group != group)) continue;
        const LayoutRowKind kind = opening ? LayoutRowKind::H : LayoutRowKind::F;
        const auto row = std::find_if(level.rows.begin(), level.rows.end(), [&](const auto& r) {
            return r.kind == kind && r.index == span.layer && (opening || r.group == group);
        });
        if (row == level.rows.end() || !row->width || span.layer != maps.size() || span.span.length % row->width)
            return cudaErrorInvalidValue;
        const auto m = matrix(input, row->width, 1, span.span.length / row->width);
        if (!m.coefficients) return cudaErrorInvalidValue;
        maps.push_back({m, level.quotient_planes != 0});
        matrices.push_back(m);
    }
    return maps.size() == level.maps ? cudaSuccess : cudaErrorInvalidValue;
}

} // namespace

struct OpeningPlan {
    std::vector<Fold> folds;
    std::vector<void*> buffers;
    CommitmentPlan* terminal{};
    ScheduledOpening* opening{};
};

bool split_recursive_commitment(const OpeningLayout& layout, unsigned level) {
    if (!level || level >= layout.levels.size() || layout.levels[level].groups.empty()) return false;
    const auto& g = layout.levels[level].groups.back();
    const unsigned bits = layout.levels[level - 1].digit_bits;
    if (!bits || bits > 8 || g.source_tensor || g.a_planes != 1) return false;
    // Limit the split to the large, narrow A matrices. Short rings and
    // wider output shapes keep the common NTT path and its row reuse.
    return g.d_a >= 256 && g.positions >= 512 && g.a_rows && g.a_rows <= 3 &&
        commit_split_fits(g.d_a, g.positions, 1u << (bits - 1), 2);
}

namespace {

template<typename T>
cudaError_t allocate(OpeningPlan& plan, T*& output, size_t count) {
    if (!count || count > SIZE_MAX / sizeof(T)) return cudaErrorInvalidValue;
    plan.buffers.push_back(nullptr);
    const auto status = cudaMalloc(&output, count * sizeof(T));
    if (status == cudaSuccess) plan.buffers.back() = output;
    return status;
}

cudaError_t prepare_groups(OpeningPlan& plan, const OpeningLayout& layout,
                           const OpeningInput& input, cudaStream_t stream) {
    for (size_t i = 0; i < layout.levels.size(); ++i) {
        const auto& l = layout.levels[i];
        auto& f = plan.folds[i];
        if (!l.d_degree || !l.d_rows || !l.variables || l.variables > 32 ||
            l.coefficient_bits > l.variables || !l.digit_bits || l.digit_bits > 8 ||
            !l.witness_digits || l.witness_digits > (size_t{1} << l.variables) ||
            l.setup_prefix_fields > input.setup_fields ||
            l.groups.empty() || l.groups.size() > 2 || (l.groups.size() > 1 && !l.quotient_planes) ||
            (i == 0 && (l.groups.size() != 1 || !l.quotient_planes)))
            return cudaErrorInvalidValue;
        f.groups.resize(l.groups.size());
        f.material.resize(l.groups.size());
        f.search.resize(l.groups.size());
        f.responses.resize(l.groups.size());
        if (l.quotient_planes) {
            f.lifted.resize(l.groups.size());
            f.packing.resize(l.groups.size());
            f.packing_products.resize(l.groups.size());
            f.inner_products.resize(l.groups.size());
        }
        for (unsigned j = 0; j < l.groups.size(); ++j) {
            const auto& g = l.groups[j];
            auto& p = f.groups[j];
            if (!g.source_length || !g.source_variables || g.source_variables > (!i && layout.onehot_k ? 35u : 32u) || !g.e_bits ||
                !g.d_a || !g.d_b || !g.a_rows || !g.a_planes || g.a_bits > 16 ||
                g.e.length % l.d_degree || !g.stream.pm1 || !g.z_planes ||
                g.z.length % g.z_planes || g.bounds.negative > UINT32_MAX || g.bounds.positive > UINT32_MAX)
                return cudaErrorInvalidValue;
            const bool final_group = j + 1 == l.groups.size();
            if (!final_group && (!i || layout.levels[i-1].setup_slot.empty() || g.source_length > input.setup_fields ||
                layout.levels[i-1].setup_prefix_fields != g.source_length ||
                g.source_length != (size_t{1} << g.source_variables) || g.source_tensor))
                return cudaErrorInvalidValue;
            if (final_group && (g.source_variables != (i ? layout.levels[i-1].variables : layout.variables) ||
                g.source_length != (i ? layout.levels[i-1].witness_digits : size_t{1} << layout.variables)))
                return cudaErrorInvalidValue;
            p.a = matrix(input, g.d_a, g.a_rows, size_t(g.positions) * g.a_planes);
            p.b = matrix(input, g.d_b, g.b_rows, g.b_columns);
            if (!p.a.coefficients || !p.b.coefficients) return cudaErrorInvalidValue;
            auto status = compression_matrices(l, input, false, j, p.maps, p.compression);
            if (status != cudaSuccess) return status;
            if (!i) {
                f.material[j].commitment = input.root_commitment;
                continue;
            }
            CommitmentSchedule schedule{p.a, g.blocks, g.positions, {g.a_planes, g.a_bits},
                final_group ? layout.levels[i-1].digit_bits : 0, g.source_tensor,
                p.b, {g.t_planes, g.t_bits}, g.slices.data(), unsigned(g.slices.size()),
                p.maps.data(), l.maps, false, 0, l.quotient_planes != 0};
            if (final_group && split_recursive_commitment(layout, i)) {
                schedule.split_inner_matrix = true;
                schedule.inner_scratch_bytes = size_t{1} << 30;
            }
            status = prepare_commitment(&p.commitment, schedule, stream);
            if (status == cudaSuccess && !final_group)
                status = record_commitment(p.commitment, input.shared_matrix, g.source_length, stream);
            if (status != cudaSuccess) return status;
            f.material[j].commitment = commitment_view(p.commitment);
        }
    }
    const auto& t = layout.terminal;
    if (t.blocks < 2 || !t.stream.degree) return cudaErrorInvalidValue;
    const size_t prefix = size_t(t.blocks - 1) * t.stream.degree;
    if (!layout.terminal_t_fields || layout.terminal_t_fields % prefix ||
        layout.terminal_t_fields / prefix > UINT32_MAX) return cudaErrorInvalidValue;
    const auto a = matrix(input, t.stream.degree, unsigned(layout.terminal_t_fields / prefix),
        size_t(t.positions) * t.inner_digit_planes);
    if (!a.coefficients) return cudaErrorInvalidValue;
    CommitmentSchedule tail{a, t.blocks, t.positions, {t.inner_digit_planes, t.inner_digit_bits},
        layout.levels.back().digit_bits, true};
    return prepare_commitment(&plan.terminal, tail, stream);
}

cudaError_t allocate_outputs(OpeningPlan& plan, const OpeningLevelLayout& level,
                              CommitmentPlan* successor, bool terminal, size_t terminal_prefix, OpeningLevel& execution) {
    auto& out = execution.output;
    auto status = allocate(plan, out.binding, 1);
    if (status == cudaSuccess) status = allocate(plan, out.first, 1);
    if (status == cudaSuccess) status = allocate(plan, out.second, 1);
    if (status == cudaSuccess && !level.setup_slot.empty()) status = allocate(plan, out.third, 1);
    size_t fields = commitment_view(successor).public_coefficients;
    if (terminal) {
        if (fields <= terminal_prefix || terminal_prefix > SIZE_MAX - 4) return cudaErrorInvalidValue;
        fields = terminal_prefix + 4;
    }
    if (!fields || fields > (SIZE_MAX - 30) / sizeof(uint64_t)) return cudaErrorInvalidValue;
    out.binding_capacity = fields * sizeof(uint64_t) + 30;
    out.next_witness_capacity = (level.witness_digits * level.digit_bits + 7) / 8;
    if (status == cudaSuccess) status = allocate(plan, out.binding_proof, out.binding_capacity);
    if (status == cudaSuccess) status = allocate(plan, out.next_witness, out.next_witness_capacity);
    if (status == cudaSuccess) status = allocate(plan, execution.row_coefficients, level.groups.size());
    return status;
}

cudaError_t prepare_fold(OpeningPlan& plan, const OpeningLayout& layout, const OpeningInput& input,
                         uint64_t* preamble, const uint8_t* digest_prefix, std::vector<ScheduledOpeningLevel>& sources,
                         size_t index, cudaStream_t stream) {
    auto& f = plan.folds[index];
    const auto& level = layout.levels[index];
    auto& execution = sources[index].execution;
    auto& source = sources[index];
    auto& material = source.material;
    const unsigned groups = unsigned(level.groups.size());
    const bool lifted = level.quotient_planes != 0;
    const auto before = index ? sources[index-1].execution.output : RecursiveFoldOutput{};
    const Duplex* transcript = before.third ? &before.third->transcript :
        before.second ? &before.second->transcript : nullptr;
    const unsigned* ok = before.third ? &before.third->success : before.second ? &before.second->success : nullptr;
    Ext* openings{};
    cudaError_t status = cudaSuccess;
    if (lifted) status = allocate(plan, openings, groups);
    if (status == cudaSuccess)
        status = compression_matrices(level, input, true, 0, f.maps, f.compression);
    size_t d_columns = 0;
    for (const auto& g : level.groups) {
        if (g.e.offset > level.witness_digits || g.e.length > level.witness_digits - g.e.offset ||
            g.e.length / level.d_degree > SIZE_MAX - d_columns) return cudaErrorInvalidValue;
        d_columns += g.e.length / level.d_degree;
    }
    const auto d = matrix(input, level.d_degree, level.d_rows, d_columns);
    if (!d.coefficients || (groups > 1 && d.rows != 1)) return cudaErrorInvalidValue;
    if (status == cudaSuccess)
        status = prepare_opening_material(&f.opening, d, level.range_basis_bits, lifted,
            f.maps.data(), level.maps, stream);
    source.opening_digit_count = d_columns * d.degree;
    if (status == cudaSuccess) status = allocate(plan, source.opening_digits, source.opening_digit_count);
    if (status != cudaSuccess) return status;

    material.groups = f.material.data();
    material.shared_matrix = input.shared_matrix;
    source.opening_material = f.opening;
    execution.groups = f.search.data();
    if (lifted) {
        source.packing = f.packing.data();
        source.binding.previous = transcript;
        source.binding.predecessor_success = ok;
        source.binding.groups = groups;
        source.binding.openings = openings;
        if (!index) {
            source.binding.preamble = preamble;
            source.binding.preamble_words = input.preamble_words;
            if (digest_prefix) {
                source.binding.digest_prefix = digest_prefix;
                source.binding.digest_prefix_bytes = input.digest_prefix_bytes;
                source.binding.root_payload = input.root_commitment.public_payload;
                source.binding.root_payload_fields = input.root_commitment.public_coefficients;
            }
        }
        material.lifted = {openings, execution.row_coefficients, nullptr,
            size_t{1} << (level.variables - level.coefficient_bits), f.lifted.data(), f.compression.data()};
        status = allocate(plan, material.lifted.lanes, material.lifted.lane_count);
        if (status != cudaSuccess) return status;
    }

    for (unsigned i = 0; i < groups; ++i) {
        auto& p = f.groups[i];
        const auto& g = level.groups[i];
        auto& m = f.material[i];
        const bool witness = index && i + 1 == groups;
        const unsigned onehot_k = !index ? layout.onehot_k : 0;
        const void* table = index ? static_cast<const void*>(input.shared_matrix) :
            onehot_k ? static_cast<const void*>(input.root_indices) : input.root_polynomial;
        const void* polynomial = witness ? static_cast<const void*>(before.next_witness)
                                         : table;
        const auto* point = !index ? input.root_point : witness ? before.second->point :
            before.third ? before.third->point : nullptr;
        const auto* value = !index ? input.root_value : witness ? &before.second->witness_evaluation :
            before.third ? &before.third->setup_evaluation : nullptr;
        const unsigned digits = witness ? layout.levels[index-1].digit_bits : 0;
        if (!point || !value) return cudaErrorInvalidValue;
        const unsigned weight = g.stream.pm1 + g.stream.pm2;

        // D consumes the groups in witness order; the transcript keeps claim order.
        size_t column = 0;
        for (const auto& other : level.groups)
            if (other.e.offset < g.e.offset) column += other.e.length / d.degree;
        m.e = source.opening_digits + column * d.degree;
        p.d = {d.degree, d.rows, unsigned(g.e.length / d.degree), d.coefficients + column * d.degree};

        FoldTerm* challenges{};
        int64_t* response{};
        status = allocate(plan, challenges, size_t(g.stream.count) * weight);
        if (status == cudaSuccess) status = allocate(plan, response, g.z.length / g.z_planes);
        if (status != cudaSuccess) return status;
        m.z = response;
        f.search[i] = {g.stream, challenges, &f.responses[i], 1, g.bounds};
        f.responses[i] = {{polynomial, g.source_length, nullptr, nullptr, 0, g.blocks, g.positions, g.d_a,
            g.a_planes, g.a_bits, witness, false, digits, onehot_k}, 0, response};

        if (lifted) {
            uint64_t* partials{}, *reduced{}, *q{}, *a{};
            status = allocate(plan, partials, size_t(g.blocks) * g.e_width);
            if (status == cudaSuccess) status = allocate(plan, reduced, g.e_width);
            if (status == cudaSuccess) status = allocate(plan, q, g.e_width);
            if (status == cudaSuccess) status = allocate(plan, a, size_t(g.a_rows) * g.d_a);
            if (status == cudaSuccess) status = allocate(plan, p.packed_success, 1);
            if (g.source_tensor) return cudaErrorInvalidValue;
            const PackingInput packing{polynomial, point, g.source_length, g.source_variables,
                g.d_a, g.stream.degree, g.positions, g.blocks, digits, !index && input.monomial, ok, onehot_k};
            if (status == cudaSuccess)
                status = prepare_packing(&p.packing, packing, partials, openings + i, p.packed_success);
            if (status == cudaSuccess)
                status = prepare_inner_quotient(&p.inner_quotient, p.a, g.blocks,
                    unsigned(std::max(g.bounds.positive, g.bounds.negative)), weight, stream);
            if (status != cudaSuccess) return status;
            m.consistency_quotient = q;
            m.a_quotients = a;
            f.packing[i] = p.packing;
            f.lifted[i] = {p.a, p.b, p.d, challenges, p.packing, p.compression.data()};
            f.packing_products[i] = {p.packing, challenges, weight, reduced, q};
            f.inner_products[i] = {p.inner_quotient, m.commitment.inner, challenges, response, a};
            source.binding.points[i] = point;
            source.binding.values[i] = value;
            source.binding.variables[i] = g.source_variables;
            source.binding.success[i] = p.packed_success;
        } else {
            if (!g.source_tensor || !digits || level.eor_batch_work) return cudaErrorInvalidValue;
            const size_t physical_count = ((g.source_length + g.d_a - 1) / g.d_a) * g.d_a;
            EorRecords* eor{};
            uint64_t* physical{}, *folded{};
            Ext* weights{}, *block_weights{};
            Duplex* checkpoint{};
            status = allocate(plan, eor, 1);
            if (status == cudaSuccess) status = allocate(plan, physical, physical_count);
            if (status == cudaSuccess) status = allocate(plan, folded, size_t(g.blocks) * g.d_a);
            if (status == cudaSuccess) status = allocate(plan, weights, g.positions);
            if (status == cudaSuccess) status = allocate(plan, block_weights, g.blocks);
            if (status == cudaSuccess) status = allocate(plan, checkpoint, 1);
            const EorInput opening{before.next_witness, point, value, transcript, g.source_length,
                digits, g.source_variables, log2_exact(g.d_a), level.eor_work, ok};
            if (status == cudaSuccess) status = prepare_eor(&f.eor, opening, eor);
            if (status != cudaSuccess) return status;
            source.eor = f.eor;
            source.trace = {opening, eor, physical_count, g.d_a, g.positions, g.blocks, physical,
                folded, weights, block_weights, checkpoint};
            material.reduced = {p.a, p.b, p.d, p.compression.data(), f.compression.data(), challenges,
                weights, block_weights, eor};
            auto& response_source = f.responses[i].input;
            response_source.source = physical;
            response_source.live_coefficients = physical_count;
            response_source.packed = false;
            response_source.centered_single = g.a_planes == 1;
            response_source.packed_bits = 0;
        }
    }

    if (lifted) {
        execution.fold.packing_products = f.packing_products.data();
        execution.fold.packing_count = groups;
        execution.fold.inner_products = f.inner_products.data();
        execution.fold.inner_count = groups;
    }
    return cudaSuccess;
}

} // namespace

cudaError_t prepare_root_commitment(CommitmentPlan** out, const OpeningLayout& layout,
                                         const uint64_t* shared_matrix, size_t setup_fields,
                                         cudaStream_t stream) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    if (!shared_matrix || !setup_fields || layout.levels.empty() ||
        layout.levels.front().groups.size() != 1) return cudaErrorInvalidValue;
    const auto& level = layout.levels.front();
    const auto& g = level.groups.front();
    const OpeningInput input{shared_matrix, setup_fields};
    try {
        std::vector<CommitmentCompression> maps;
        std::vector<CommitmentMatrix> matrices;
        auto status = compression_matrices(level, input, false, 0, maps, matrices);
        if (status != cudaSuccess) return status;
        const auto a = matrix(input, g.d_a, g.a_rows, size_t(g.positions) * g.a_planes);
        const auto b = matrix(input, g.d_b, g.b_rows, g.b_columns);
        const CommitmentSchedule schedule{a, g.blocks, g.positions, {g.a_planes, g.a_bits}, 0, false,
            b, {g.t_planes, g.t_bits}, g.slices.data(), unsigned(g.slices.size()), maps.data(), level.maps,
            false, 0, level.quotient_planes != 0, layout.onehot_k};
        return prepare_commitment(out, schedule, stream);
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
}

cudaError_t build_opening(OpeningPlan** result, const OpeningLayout& layout,
                               const OpeningInput& input, cudaStream_t stream) {
    if (!result) return cudaErrorInvalidValue;
    *result = nullptr;
    if (!stream || layout.levels.empty() || !layout.variables || layout.variables > (layout.onehot_k ? 35u : 32u) ||
        !input.shared_matrix || !input.root_point || !input.root_value ||
        (layout.onehot_k ? !input.root_indices || input.root_polynomial : !input.root_polynomial || input.root_indices) ||
        layout.onehot_k != input.root_commitment.onehot_k ||
        !input.preamble || !input.preamble_words || !input.root_commitment.public_payload ||
        bool(input.digest_prefix) != bool(input.digest_prefix_bytes) ||
        (layout.onehot_k && !input.digest_prefix))
        return cudaErrorInvalidValue;

    std::unique_ptr<OpeningPlan, decltype(&free_opening)> plan(
        new (std::nothrow) OpeningPlan, free_opening);
    if (!plan) return cudaErrorMemoryAllocation;
    try {
        plan->folds.resize(layout.levels.size());
        std::vector<ScheduledOpeningLevel> sources(layout.levels.size());
        uint64_t* preamble{};
        auto status = allocate(*plan, preamble, input.preamble_words);
        if (status == cudaSuccess)
            status = cudaMemcpyAsync(preamble, input.preamble, size_t(input.preamble_words) * 8,
                cudaMemcpyHostToDevice, stream);
        uint8_t* digest_prefix{};
        if (status == cudaSuccess && input.digest_prefix) {
            status = allocate(*plan, digest_prefix, input.digest_prefix_bytes);
            if (status == cudaSuccess)
                status = cudaMemcpyAsync(digest_prefix, input.digest_prefix, input.digest_prefix_bytes,
                    cudaMemcpyHostToDevice, stream);
        }
        if (status == cudaSuccess) status = prepare_groups(*plan, layout, input, stream);
        for (size_t i = 0; status == cudaSuccess && i < sources.size(); ++i) {
            const bool last = i + 1 == sources.size();
            auto* successor = last ? plan->terminal : plan->folds[i+1].groups.back().commitment;
            sources[i].material.successor = successor;
            status = allocate_outputs(*plan, layout.levels[i], successor, last, layout.terminal_t_fields,
                sources[i].execution);
        }
        for (size_t i = 0; status == cudaSuccess && i < sources.size(); ++i)
            status = prepare_fold(*plan, layout, input, preamble, digest_prefix, sources, i, stream);
        int device{}, sms{};
        if (status == cudaSuccess) status = cudaGetDevice(&device);
        if (status == cudaSuccess) status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        if (status == cudaSuccess)
            status = build_scheduled_opening(&plan->opening, layout, sources.data(), unsigned(sources.size()),
                4 * unsigned(sms), stream, input.profile);
        if (status == cudaSuccess) *result = plan.release();
        return status;
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
}

const AkitaOpeningPlan* opening_graph(const OpeningPlan* plan) {
    return plan ? scheduled_opening_graph(plan->opening) : nullptr;
}

void free_opening(OpeningPlan* plan) {
    if (!plan) return;
    free_scheduled_opening(plan->opening);
    for (auto& f : plan->folds) {
        free_eor(f.eor);
        free_opening_material(f.opening);
        for (auto& g : f.groups) {
            free_packing(g.packing);
            free_inner_quotient(g.inner_quotient);
            free_commitment(g.commitment);
        }
    }
    free_commitment(plan->terminal);
    for (auto* buffer : plan->buffers) cudaFree(buffer);
    delete plan;
}

} // namespace akita_cuda

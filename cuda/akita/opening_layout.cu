#include "opening_layout.cuh"
#include "field_digest.cuh"
#include "scheduled_stage3.cuh"
#include "duplex.cuh"

#include <algorithm>
#include <memory>
#include <new>
#include <string>

namespace akita_cuda {
namespace {

bool tag(std::istream& file, const char* expected) {
    std::string token;
    return bool(file >> token) && token == expected;
}

bool span(std::istream& file, LayoutSpan& value, size_t live) {
    return bool(file >> value.offset >> value.length) && value.offset <= live && value.length <= live - value.offset;
}

bool kind(std::istream& file, LayoutRowKind& value) {
    std::string token;
    if (!(file >> token)) return false;
    if (token == "consistency") value = LayoutRowKind::Consistency;
    else if (token == "a") value = LayoutRowKind::A;
    else if (token == "b") value = LayoutRowKind::B;
    else if (token == "d") value = LayoutRowKind::D;
    else if (token == "f") value = LayoutRowKind::F;
    else if (token == "h") value = LayoutRowKind::H;
    else return false;
    return true;
}

bool group(std::istream& file, LayoutGroup& g, unsigned id, size_t live, bool with_sources, unsigned max_source_variables) {
    unsigned index, check_l2, slice_count;
    auto& s = g.stream;
    auto& b = g.bounds;
    if (!tag(file, "group") || !(file >> index >> g.claims >> g.blocks >> g.e_width >> g.d_a >> g.d_b >> g.positions
        >> g.a_rows >> g.b_rows >> g.a_planes >> g.a_bits >> g.e_planes >> g.e_bits >> g.t_planes >> g.t_bits)
        || index != id || g.claims != 1 || !g.blocks || !g.d_a || !g.d_b || g.d_a % g.d_b ||
        !g.positions || !g.a_rows || !g.b_rows) return false;
    s.ambient_degree = g.d_a;
    if (!tag(file, "fold") || !(file >> s.degree >> s.pm1 >> s.pm2 >> g.z_planes >> s.count
        >> s.candidates >> s.candidate_bits >> s.norm_threshold >> b.negative >> b.positive
        >> check_l2 >> b.l2_sq_cap.lo >> b.l2_sq_cap.hi) || check_l2 > 1 || s.count != g.blocks) return false;
    b.check_l2 = check_l2;
    if (!tag(file, "slices") || !(file >> slice_count >> g.b_columns) || !slice_count ||
        slice_count > g.blocks || !g.b_columns) return false;
    g.slices.resize(slice_count);
    unsigned begin = 0;
    for (auto& slice : g.slices) {
        if (!(file >> slice.begin_block >> slice.end_block) || slice.begin_block != begin ||
            slice.end_block <= begin || slice.end_block > g.blocks) return false;
        begin = slice.end_block;
    }
    if (begin != g.blocks) return false;
    if (with_sources) {
        unsigned tensor;
        if (!tag(file, "source") || !(file >> g.source_variables >> g.source_length >> tensor) ||
            !g.source_variables || g.source_variables > max_source_variables || !g.source_length ||
            g.source_length > (size_t{1} << g.source_variables) || tensor > 1)
            return false;
        g.source_tensor = tensor;
    }
    return tag(file, "z") && span(file, g.z, live) && tag(file, "e") && span(file, g.e, live)
        && tag(file, "t") && span(file, g.t, live);
}

bool level(std::istream& file, OpeningLevelLayout& l, unsigned index, bool with_sources, unsigned max_source_variables) {
    unsigned groups, rows;
    if (!tag(file, "level") || !(file >> l.ordinal >> groups >> l.witness_digits >> l.digit_bits
        >> l.range_basis_bits >> l.tau1_bits >> l.variables >> l.coefficient_bits >> rows >> l.quotient_planes
        >> l.maps >> l.d_rows >> l.d_degree >> l.payload_fields) || l.ordinal != index ||
        !groups || !rows || !l.witness_digits || !l.digit_bits || l.digit_bits > 8 || !l.variables ||
        l.variables > 32 || l.coefficient_bits > l.variables || !l.range_basis_bits ||
        l.range_basis_bits > l.digit_bits || l.tau1_bits > 32 || rows >= (uint64_t{1} << l.tau1_bits) ||
        !l.d_rows || !l.d_degree || !l.payload_fields) return false;
    if (!tag(file, "work") || !(file >> l.eor_work >> l.eor_batch_work >> l.row_work >> l.fold_work
        >> l.alpha_work >> l.tau0_work >> l.tau1_work >> l.range_work[0] >> l.range_work[1]
        >> l.norm_subclaim_work >> l.norm_merge_work >> l.norm_virtual_work >> l.stage2_work)
        || !tag(file, "compression_work") || !(file >> l.compression_work)) return false;
    l.groups.resize(groups);
    for (unsigned id = 0; id < groups; ++id)
        if (!group(file, l.groups[id], id, l.witness_digits, with_sources, max_source_variables)) return false;
    l.rows.resize(rows);
    for (auto& row : l.rows) {
        if (!tag(file, "row") || !kind(file, row.kind) ||
            !(file >> row.group >> row.index >> row.subindex >> row.width) ||
            !span(file, row.quotient, l.witness_digits) || !row.width || row.group >= groups ||
            row.quotient.length != size_t(row.width) * l.quotient_planes) return false;
    }
    for (unsigned layer = 0; layer < l.maps; ++layer) {
        std::vector<bool> found(groups);
        for (unsigned id = 0; id < groups; ++id) {
            LayoutCompressionSpan f{false, 0, 0, {}, 0};
            if (!tag(file, "f") || !(file >> f.layer >> f.group) || f.layer != layer
                || f.group >= groups || found[f.group] ||
                !span(file, f.span, l.witness_digits) || !(file >> f.real_digits) ||
                f.real_digits > f.span.length) return false;
            found[f.group] = true;
            l.compression.push_back(f);
        }
        LayoutCompressionSpan h{true, 0, 0, {}, 0};
        if (!tag(file, "h") || !(file >> h.layer) || h.layer != layer ||
            !span(file, h.span, l.witness_digits) || !(file >> h.real_digits) || h.real_digits > h.span.length)
            return false;
        l.compression.push_back(h);
    }
    unsigned slot_size;
    if (!tag(file, "setup") || !(file >> l.setup_prefix_fields >> l.setup_base_degree >> l.setup_active_rows >> slot_size))
        return false;
    if (!slot_size) return !l.setup_prefix_fields && !l.setup_base_degree && !l.setup_active_rows;
    if (slot_size > 1024 || !l.setup_base_degree || (l.setup_base_degree & (l.setup_base_degree - 1)) ||
        !l.setup_prefix_fields || (l.setup_prefix_fields & (l.setup_prefix_fields - 1)) ||
        !l.setup_active_rows || l.setup_active_rows > l.setup_prefix_fields / l.setup_base_degree)
        return false;
    l.setup_slot.resize(slot_size);
    for (auto& byte : l.setup_slot) {
        unsigned value;
        if (!(file >> value) || value > UINT8_MAX) return false;
        byte = uint8_t(value);
    }
    return true;
}

bool terminal(std::istream& file, OpeningLayout& result) {
    auto& t = result.terminal;
    auto& s = t.stream;
    auto& b = t.bounds;
    unsigned n, check_l2;
    if (!tag(file, "terminal") || !(file >> result.terminal_witness_digits >> s.degree >> t.positions >> t.blocks
        >> t.inner_digit_planes >> t.inner_digit_bits >> result.terminal_e_fields >> result.terminal_t_fields
        >> result.terminal_z_fields >> b.negative >> b.rice_width >> b.rice_low_bits >> b.rice_payload_bytes >> s.pm1 >> s.pm2
        >> s.candidates >> s.candidate_bits >> s.norm_threshold >> t.opening.point_work >> t.fold_work >> n)
        || !tag(file, "norm") || !(file >> check_l2 >> b.l2_sq_cap.lo >> b.l2_sq_cap.hi)
        || check_l2 > 1 || !s.degree || (s.degree & (s.degree - 1)) || !b.negative || b.negative > INT32_MAX
        || n != result.levels.back().variables || result.terminal_witness_digits != result.levels.back().witness_digits)
        return false;
    s.ambient_degree = s.degree;
    s.count = t.blocks;
    b.positive = b.negative;
    b.check_l2 = check_l2;
    t.opening.ring_bits = unsigned(__builtin_ctz(s.degree));
    t.opening.variables = n;
    return true;
}

const uint64_t* rows_at(const uint64_t* base, size_t size, size_t row, unsigned width) {
    if (!base || size < width || row > (size - width) / width) return nullptr;
    return base + row * width;
}

const uint64_t* quotient_source(const LayoutRow& row, const OpeningLevelLayout& level,
                                 const GroupMaterial* groups, OpeningMaterialView opening) {
    const auto& material = groups[row.group];
    const auto& group = level.groups[row.group];
    const auto& commit = material.commitment;
    switch (row.kind) {
    case LayoutRowKind::Consistency: return material.consistency_quotient;
    case LayoutRowKind::A:
        return rows_at(material.a_quotients, size_t(group.a_rows) * group.d_a, row.index, row.width);
    case LayoutRowKind::B:
        return rows_at(commit.outer_quotients, commit.outer_coefficients,
                       size_t(row.index) * group.b_rows + row.subindex, row.width);
    case LayoutRowKind::D:
        return rows_at(opening.quotient, opening.coefficients, row.index, row.width);
    case LayoutRowKind::F:
        return row.index < commit.stage_count && commit.stages[row.index].coefficients == row.width
            ? commit.stages[row.index].quotient : nullptr;
    case LayoutRowKind::H:
        return row.index < opening.stage_count && opening.stages[row.index].coefficients == row.width
            ? opening.stages[row.index].quotient : nullptr;
    }
    return nullptr;
}

bool public_rhs(const LayoutRow& row, const OpeningLevelLayout& level, const GroupMaterial* groups,
                 OpeningMaterialView opening, RingRhsRow& result) {
    const auto& commit = groups[row.group].commitment;
    if (!level.maps && row.kind == LayoutRowKind::B) {
        const auto& group = level.groups[row.group];
        result = {0, row.width, false, rows_at(commit.outer, commit.outer_coefficients,
                  size_t(row.index) * group.b_rows + row.subindex, row.width)};
        return result.source != nullptr;
    }
    if (!level.maps && row.kind == LayoutRowKind::D) {
        result = {0, row.width, false, rows_at(opening.image, opening.coefficients, row.index, row.width)};
        return result.source != nullptr;
    }
    if (level.maps && row.index == level.maps - 1 && row.kind == LayoutRowKind::F) {
        result = {0, row.width, false, commit.public_payload};
        return result.source && commit.public_coefficients == row.width;
    }
    if (level.maps && row.index == level.maps - 1 && row.kind == LayoutRowKind::H) {
        result = {0, row.width, false, opening.public_payload};
        return result.source && opening.public_coefficients == row.width;
    }
    result = {};
    return true;
}

} // namespace

bool read_opening_layout(std::istream& file, OpeningLayout& result) {
    OpeningLayout parsed{};
    unsigned count;
    std::string version;
    if (!(file >> version) || (version != "AKOPENINGLAYOUT2" && version != "AKOPENINGLAYOUT3" &&
        version != "AKOPENINGLAYOUT4") ||
        !(file >> parsed.variables >> count) || !count) return false;
    const bool with_sources = version != "AKOPENINGLAYOUT2";
    if (version == "AKOPENINGLAYOUT4" &&
        (!tag(file, "onehot") || !(file >> parsed.onehot_k) || parsed.onehot_k != 16))
        return false;
    try {
        parsed.levels.resize(count);
        for (unsigned i = 0; i < count; ++i)
            if (!level(file, parsed.levels[i], i, with_sources, !i && parsed.onehot_k ? 35 : 32)) return false;
        if (!terminal(file, parsed) || (file >> std::ws).peek() != std::istream::traits_type::eof())
            return false;
    } catch (const std::bad_alloc&) {
        return false;
    }
    result = std::move(parsed);
    return true;
}

struct ScheduledWitness {
    WitnessPlan* packed{};
    std::vector<RingRhsRow> host_rows;
    RingRhsRow* rows{};
    unsigned max_width{};
    Stage1Schedule stage1{};
    Stage2Schedule stage2{};
    PhysicalSegment physical{};
};

cudaError_t prepare_scheduled_witness(ScheduledWitness** out, const OpeningLevelLayout& level,
                                      const GroupMaterial* groups, unsigned count,
                                      OpeningMaterialView opening, cudaStream_t stream) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    if (!groups || !count || count != level.groups.size() || opening.stage_count != level.maps ||
        !level.range_basis_bits || level.range_basis_bits > 8 ||
        opening.coefficients != size_t(level.d_rows) * level.d_degree ||
        (opening.stage_count && !opening.stages) || opening.public_coefficients != level.payload_fields)
        return cudaErrorInvalidValue;
    std::unique_ptr<ScheduledWitness, decltype(&free_scheduled_witness)> plan(
        new (std::nothrow) ScheduledWitness, free_scheduled_witness);
    if (!plan) return cudaErrorMemoryAllocation;
    std::vector<WitnessSegment> segments;
    try {
        segments.reserve(3 * size_t(count) + level.rows.size() + level.compression.size());
        for (unsigned i = 0; i < count; ++i) {
            const auto& m = groups[i];
            const auto& g = level.groups[i];
            const size_t inner_count = size_t(g.blocks) * g.a_rows * g.d_a;
            const size_t z_count = size_t(g.positions) * g.a_planes * g.d_a;
            if (!m.z || !m.e || !m.commitment.inner || m.commitment.inner_coefficients != inner_count
                || m.commitment.stage_count != level.maps || (level.maps && !m.commitment.stages)
                || g.z.length != z_count * g.z_planes || g.e.length != size_t(g.blocks) * g.e_width * g.e_planes
                || g.t.length != inner_count * g.t_planes) return cudaErrorInvalidValue;
            segments.push_back({g.z.offset, g.z.length, m.z, z_count, WitnessEncoding::CenteredRows,
                                g.d_a, g.z_planes, g.e_bits});
            segments.push_back({g.e.offset, g.e.length, m.e, g.e.length, WitnessEncoding::SignedDigits, 0, 0, g.e_bits});
            segments.push_back({g.t.offset, g.t.length, m.commitment.inner, inner_count, WitnessEncoding::CanonicalRows,
                                g.d_b, g.t_planes, g.t_bits});
        }
        for (const auto& comp : level.compression) {
            if (comp.layer >= level.maps || (!comp.opening && comp.group >= count)) return cudaErrorInvalidValue;
            const auto& stage = comp.opening ? opening.stages[comp.layer] : groups[comp.group].commitment.stages[comp.layer];
            if (!stage.packed_negative_binary || stage.packed_bytes != (comp.real_digits + 7) / 8)
                return cudaErrorInvalidValue;
            segments.push_back({comp.span.offset, comp.span.length, stage.packed_negative_binary,
                comp.real_digits, WitnessEncoding::NegativeBinary});
        }
        plan->host_rows.reserve(level.rows.size());
        for (const auto& row : level.rows) {
            if (!row.width || row.group >= count) return cudaErrorInvalidValue;
            RingRhsRow rhs{};
            if (!public_rhs(row, level, groups, opening, rhs)) return cudaErrorInvalidValue;
            plan->max_width = std::max(plan->max_width, rhs.width);
            plan->host_rows.push_back(rhs);
            if (!row.quotient.length) continue;
            const auto* source = quotient_source(row, level, groups, opening);
            if (!source) return cudaErrorInvalidValue;
            segments.push_back({row.quotient.offset, row.quotient.length, source, row.width,
                WitnessEncoding::CanonicalRows, row.width, level.quotient_planes, level.range_basis_bits});
        }
        std::sort(segments.begin(), segments.end(), [](const auto& a, const auto& b) { return a.offset < b.offset; });
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
    plan->max_width = std::max(1u, plan->max_width);
    plan->stage1 = {level.witness_digits, level.digit_bits, level.variables, 1u << level.range_basis_bits,
                    {level.range_work[0], level.range_work[1]}, level.norm_merge_work};
    plan->stage2 = {level.maps != 0, level.norm_virtual_work, level.compression_work, level.stage2_work,
                    level.coefficient_bits};
    if (level.groups.front().bounds.check_l2) {
        const auto& g = level.groups.front();
        if (count != 1 || !g.z_planes || level.norm_subclaim_work) return cudaErrorInvalidValue;
        const size_t physical_count = g.z.length / g.z_planes;
        plan->physical = {0, physical_count, g.z.offset};
        plan->stage1.physical = {&plan->physical, 1, physical_count, g.d_a, g.z_planes,
                                 g.e_bits, g.bounds.l2_sq_cap};
    }
    auto status = prepare_witness(&plan->packed, segments.data(), unsigned(segments.size()),
                                  level.witness_digits, level.digit_bits, stream);
    const size_t bytes = plan->host_rows.size() * sizeof(RingRhsRow);
    if (status == cudaSuccess) status = cudaMalloc(&plan->rows, bytes);
    if (status == cudaSuccess) status = cudaMemcpyAsync(plan->rows, plan->host_rows.data(), bytes, cudaMemcpyHostToDevice, stream);
    if (status == cudaSuccess) *out = plan.release();
    return status;
}

void bind_scheduled_witness(const ScheduledWitness* plan, RecursiveFoldInput& input) {
    if (!plan) return;
    input.witness = plan->packed;
    input.rhs = nullptr;
    input.rhs_coefficients = 0;
    input.rhs_rows = plan->rows;
    input.rhs_row_count = unsigned(plan->host_rows.size());
    input.rhs_max_width = plan->max_width;
    input.stage1 = plan->stage1;
    input.stage2 = plan->stage2;
}

void free_scheduled_witness(ScheduledWitness* plan) {
    if (!plan) return;
    free_witness(plan->packed);
    cudaFree(plan->rows);
    delete plan;
}

struct ScheduledFold {
    ScheduledWitness* witness{};
    WitnessBindingPlan* binding{};
    LiftedRelationPlan* lifted{};
    ReducedRelationPlan* reduced{};
    ScheduledStage3* third{};
    Stage3Setup setup{};
    WitnessBindingRecords* records{};
    const uint64_t* payload{};
    unsigned fold_work, row_work, group_count;
    size_t payload_fields;
};

cudaError_t prepare_scheduled_fold(ScheduledFold** out, const OpeningLevelLayout& level,
                                  const ScheduledFoldInput& input, WitnessBindingRecords* binding,
                                  cudaStream_t stream) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    if (!input.successor || !binding || level.groups.empty() || level.groups.size() > UINT32_MAX ||
        (!level.setup_slot.empty() && (!input.shared_matrix || input.terminal_tail_fields)))
        return cudaErrorInvalidValue;
    std::unique_ptr<ScheduledFold, decltype(&free_scheduled_fold)> plan(
        new (std::nothrow) ScheduledFold{}, free_scheduled_fold);
    if (!plan) return cudaErrorMemoryAllocation;
    plan->fold_work = level.fold_work;
    plan->row_work = level.row_work;
    plan->payload_fields = level.payload_fields;
    plan->group_count = unsigned(level.groups.size());
    plan->records = binding;
    plan->payload = input.opening.public_payload;
    const WitnessBindingSchedule handoff{input.terminal_tail_fields, level.alpha_work, level.tau0_work,
        level.tau1_work, level.variables, level.tau1_bits, level.coefficient_bits};
    auto status = prepare_witness_binding(&plan->binding, input.successor, handoff);
    if (status == cudaSuccess) status = prepare_scheduled_witness(&plan->witness, level, input.groups,
        plan->group_count, input.opening, stream);
    if (status == cudaSuccess && level.quotient_planes)
        status = prepare_lifted_relation(&plan->lifted, level, input.lifted, stream);
    if (status == cudaSuccess && !level.quotient_planes)
        status = prepare_reduced_relation(&plan->reduced, level, input.reduced, stream);
    if (status == cudaSuccess && !level.setup_slot.empty()) {
        status = prepare_scheduled_stage3(&plan->third, level, input.shared_matrix, binding, stream);
        plan->setup = scheduled_stage3_view(plan->third);
    }
    if (status == cudaSuccess) *out = plan.release();
    return status;
}

void bind_scheduled_fold(const ScheduledFold* plan, OpeningLevel& level) {
    if (!plan) return;
    bind_scheduled_witness(plan->witness, level.fold);
    level.group_count = plan->group_count;
    level.row_count = plan->group_count; // the admitted catalog has one claim per group
    level.row_work = plan->row_work;
    level.fold_work = plan->fold_work;
    level.payload_fields = plan->payload_fields;
    level.opening_payload = plan->payload;
    level.output.binding = plan->records;
    level.fold.binding = plan->binding;
    level.fold.lifted_relation = plan->lifted;
    level.fold.reduced = plan->reduced;
    level.fold.setup = plan->third ? &plan->setup : nullptr;
}

void free_scheduled_fold(ScheduledFold* plan) {
    if (!plan) return;
    free_scheduled_stage3(plan->third);
    free_lifted_relation(plan->lifted);
    free_reduced_relation(plan->reduced);
    free_scheduled_witness(plan->witness);
    free_witness_binding(plan->binding);
    delete plan;
}

struct ScheduledOpening {
    std::vector<ScheduledFold*> folds;
    std::vector<cudaGraph_t> preparation;
    std::vector<cudaGraph_t> material;
    std::vector<OpeningFragment> eor_fragments;
    struct Checkpoint { Duplex transcript; unsigned success; };
    std::vector<Checkpoint*> checkpoints;
    AkitaOpeningPlan* graph{};
};

namespace {

__device__ void absorb_extensions(DuplexWarp& state, const Ext* values, unsigned count) {
    const unsigned lane = threadIdx.x;
    for (unsigned first = 0; first < 2 * count; first += 32) {
        const unsigned take = min(2 * count - first, 32u);
        uint64_t word = 0;
        if (lane < take) {
            const auto v = values[(first + lane) / 2];
            word = lane & 1 ? v.c1 : v.c0;
        }
        state.absorb_words(word, take);
    }
}

__global__ void bind_packed_claims(PackingBinding b, ScheduledOpening::Checkpoint* checkpoint) {
    bool ok = !b.predecessor_success || *b.predecessor_success;
    if (ok) for (unsigned i = 0; i < b.groups; ++i) {
        if (!*b.success[i]) {
            ok = false;
            break;
        }
        const auto actual = b.openings[i], claim = *b.values[i];
        ok &= actual.c0 == claim.c0 && actual.c1 == claim.c1;
    }
    if (!threadIdx.x) checkpoint->success = ok;
    if (!ok) return;
    auto state = b.previous ? DuplexWarp(*b.previous) : DuplexWarp();
    if (b.preamble) for (unsigned start = 0; start < b.preamble_words; start += 32) {
        const unsigned count = min(b.preamble_words - start, 32u);
        const auto word = threadIdx.x < count ? b.preamble[start + threadIdx.x] : 0;
        state.absorb_words(word, count);
    }
    if (b.digest_prefix) {
        const auto lane = commitment_digest_lane(b.digest_prefix, b.digest_prefix_bytes,
            b.root_payload, b.root_payload_fields);
        state.absorb_words(lane, 4);
    }
    for (unsigned i = 0; i < b.groups; ++i)
        absorb_extensions(state, b.points[i], b.variables[i]);
    absorb_extensions(state, b.openings, b.groups);
    state.store(checkpoint->transcript);
}

cudaError_t prepare_opening_material_graphs(const ScheduledOpeningLevel& source,
                                          const OpeningLevelLayout& level,
                                          ScheduledOpening::Checkpoint* checkpoint,
                                          cudaGraph_t* preparation, cudaGraph_t* material,
                                          cudaStream_t stream) {
    if (!source.opening_material || !source.opening_digits ||
        source.opening_digit_count != opening_material_digit_count(source.opening_material) ||
        bool(source.packing) != bool(level.quotient_planes) ||
        (!source.packing && (!source.eor || !source.trace.checkpoint || level.groups.size() != 1)))
        return cudaErrorInvalidValue;
    size_t expected = 0;
    for (const auto& group : level.groups) {
        if (group.e.length > source.opening_digit_count - expected) return cudaErrorInvalidValue;
        expected += group.e.length;
    }
    if (expected != source.opening_digit_count) return cudaErrorInvalidValue;

    std::vector<unsigned> order;
    try {
        order.resize(level.groups.size());
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
    for (unsigned i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](auto a, auto b) {
        return level.groups[a].e.offset < level.groups[b].e.offset;
    });

    auto status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (status != cudaSuccess) return status;
    if (source.packing) {
        size_t next = 0;
        for (unsigned i : order) {
            const auto& group = level.groups[i];
            if (!source.material.lifted.groups || source.material.lifted.groups[i].packing != source.packing[i] ||
                packing_digit_count(source.packing[i], group.e_planes) != group.e.length ||
                source.material.groups[i].e != source.opening_digits + next) {
                status = cudaErrorInvalidValue;
                break;
            }
            status = record_packing(source.packing[i], stream);
            if (status == cudaSuccess)
                status = record_packing_digits(source.packing[i], level.d_degree, group.e_planes,
                    group.e_bits, source.opening_digits + next, stream);
            if (status != cudaSuccess) break;
            next += group.e.length;
        }
    } else {
        const auto& group = level.groups.front();
        if (source.material.groups[0].e != source.opening_digits ||
            source.trace.blocks != group.blocks || source.trace.degree != group.e_width ||
            source.trace.eor != source.material.reduced.eor ||
            source.trace.weights != source.material.reduced.position_weights ||
            source.trace.block_weights != source.material.reduced.block_weights)
            status = cudaErrorInvalidValue;
        if (status == cudaSuccess) status = record_eor(source.eor, stream);
        if (status == cudaSuccess) status = record_evaluation_trace(source.trace, stream);
        if (status == cudaSuccess)
            status = record_evaluation_trace_digits(source.trace, level.d_degree, group.e_planes,
                group.e_bits, source.opening_digits, stream);
    }
    if (status == cudaSuccess && checkpoint) {
        bind_packed_claims<<<1, 32, 0, stream>>>(source.binding, checkpoint);
        status = cudaGetLastError();
    }
    const auto end = cudaStreamEndCapture(stream, preparation);
    if (status != cudaSuccess) return status;
    if (end != cudaSuccess) return end;
    status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (status != cudaSuccess) return status;
    status = record_opening_material(source.opening_material, source.opening_digits, stream);
    const auto material_end = cudaStreamEndCapture(stream, material);
    return status == cudaSuccess ? material_end : status;
}

} // namespace

cudaError_t build_scheduled_opening(ScheduledOpening** out, const OpeningLayout& layout,
                                   const ScheduledOpeningLevel* sources, unsigned count,
                                   unsigned grind_blocks, cudaStream_t stream, bool profile) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    if (!sources || !count || count != layout.levels.size() || !grind_blocks)
        return cudaErrorInvalidValue;
    std::unique_ptr<ScheduledOpening, decltype(&free_scheduled_opening)> plan(
        new (std::nothrow) ScheduledOpening{}, free_scheduled_opening);
    if (!plan) return cudaErrorMemoryAllocation;

    std::vector<OpeningLevel> levels;
    try {
        plan->folds.resize(count);
        plan->preparation.resize(count);
        plan->material.resize(count);
        plan->eor_fragments.resize(count);
        plan->checkpoints.resize(count);
        levels.resize(count);
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
    for (unsigned i = 0; i < count; ++i) {
        auto material = sources[i].material;
        if (i + 1 == count) {
            const size_t fields = commitment_view(material.successor).public_coefficients;
            if (fields <= layout.terminal_t_fields || fields - layout.terminal_t_fields > UINT32_MAX)
                return cudaErrorInvalidValue;
            material.terminal_tail_fields = unsigned(fields - layout.terminal_t_fields);
        } else {
            material.terminal_tail_fields = 0;
        }
        auto& execution = levels[i] = sources[i].execution;
        const auto& level = layout.levels[i];
        if (bool(execution.output.third) != !level.setup_slot.empty() || !execution.row_coefficients ||
            !material.groups)
            return cudaErrorInvalidValue;
        if (sources[i].opening_material) {
            if (execution.preparation || execution.opening_material) return cudaErrorInvalidValue;
            material.opening = opening_material(sources[i].opening_material);
            ScheduledOpening::Checkpoint*& checkpoint = plan->checkpoints[i];
            if (sources[i].binding.groups) {
                const auto& b = sources[i].binding;
                if (!level.quotient_planes || b.groups > 2 || b.groups != level.groups.size() ||
                    !b.openings || (i ? !b.previous || b.preamble : b.previous || !b.preamble || !b.preamble_words) ||
                    (b.digest_prefix && (i || !b.digest_prefix_bytes || !b.root_payload || !b.root_payload_fields)))
                    return cudaErrorInvalidValue;
                for (unsigned g = 0; g < b.groups; ++g)
                    if (!b.points[g] || !b.values[g] || !b.success[g] || !b.variables[g] || b.variables[g] > (!i && layout.onehot_k ? 35u : 32u))
                        return cudaErrorInvalidValue;
                const auto status = cudaMalloc(&checkpoint, sizeof(ScheduledOpening::Checkpoint));
                if (status != cudaSuccess) return status;
                execution.transcript = &checkpoint->transcript;
                execution.preparation_success = &checkpoint->success;
            }
            const auto status = prepare_opening_material_graphs(sources[i], level, checkpoint,
                &plan->preparation[i], &plan->material[i], stream);
            if (status != cudaSuccess) return status;
            execution.preparation = plan->preparation[i];
            execution.opening_material = plan->material[i];
            if (!level.quotient_planes) {
                if (execution.preparation_count) return cudaErrorInvalidValue;
                const auto& trace = sources[i].trace;
                plan->eor_fragments[i] = {trace.eor->proof, eor_proof_capacity, &trace.eor->proof_size,
                    nullptr, &trace.eor->success};
                execution.preparation_proof = &plan->eor_fragments[i];
                execution.preparation_count = 1;
                execution.preparation_success = &trace.eor->success;
                execution.transcript = trace.checkpoint;
            }
        }
        if (level.quotient_planes)
            material.lifted.coefficients = execution.row_coefficients;
        const auto status = prepare_scheduled_fold(&plan->folds[i], level, material, execution.output.binding, stream);
        if (status != cudaSuccess) return status;
        bind_scheduled_fold(plan->folds[i], execution);
        execution.grind_blocks = grind_blocks;
    }
    auto terminal = layout.terminal;
    terminal.grind_blocks = grind_blocks;
    const auto status = build_opening_graph(&plan->graph, levels.data(), count, terminal, stream, profile);
    if (status == cudaSuccess) *out = plan.release();
    return status;
}

const AkitaOpeningPlan* scheduled_opening_graph(const ScheduledOpening* plan) {
    return plan ? plan->graph : nullptr;
}

void free_scheduled_opening(ScheduledOpening* plan) {
    if (!plan) return;
    free_opening_graph(plan->graph);
    for (auto graph : plan->preparation)
        if (graph) cudaGraphDestroy(graph);
    for (auto graph : plan->material)
        if (graph) cudaGraphDestroy(graph);
    for (auto* fold : plan->folds) free_scheduled_fold(fold);
    for (auto* checkpoint : plan->checkpoints) cudaFree(checkpoint);
    delete plan;
}

} // namespace akita_cuda

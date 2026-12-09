#pragma once

#include "opening_graph.cuh"
#include "inner_quotient.cuh"

#include <istream>
#include <vector>

namespace akita_cuda {

struct LayoutSpan { size_t offset, length; };

struct LayoutGroup {
    unsigned claims, blocks, e_width, d_a, d_b, positions, a_rows, b_rows;
    unsigned a_planes, a_bits, e_planes, e_bits, t_planes, t_bits, z_planes;
    SparseStream stream;
    ResponseBounds bounds;
    LayoutSpan z, e, t;
    std::vector<CommitmentSlice> slices;
    unsigned b_columns;
    unsigned source_variables{};
    size_t source_length{};
    bool source_tensor{};
};

enum class LayoutRowKind { Consistency, A, B, D, F, H };

struct LayoutRow {
    LayoutRowKind kind;
    unsigned group, index, subindex, width;
    LayoutSpan quotient;
};

struct LayoutCompressionSpan {
    bool opening;
    unsigned layer, group;
    LayoutSpan span;
    size_t real_digits;
};

struct OpeningLevelLayout {
    unsigned ordinal, digit_bits, range_basis_bits, tau1_bits, variables, coefficient_bits, quotient_planes;
    unsigned maps, d_rows, d_degree, payload_fields;
    unsigned eor_work, eor_batch_work, row_work, fold_work, alpha_work, tau0_work, tau1_work;
    unsigned range_work[2], norm_subclaim_work, norm_merge_work, norm_virtual_work, stage2_work, compression_work;
    size_t witness_digits;
    std::vector<LayoutGroup> groups;
    std::vector<LayoutRow> rows;
    std::vector<LayoutCompressionSpan> compression;
    size_t setup_prefix_fields{}, setup_active_rows{};
    unsigned setup_base_degree{};
    std::vector<uint8_t> setup_slot;
};

struct OpeningLayout {
    unsigned variables;
    std::vector<OpeningLevelLayout> levels;
    TerminalOpeningInput terminal;
    size_t terminal_witness_digits, terminal_e_fields, terminal_t_fields, terminal_z_fields;
    unsigned onehot_k{};
};

// Parse only the exact version emitted by opening-layout.rs.
bool read_opening_layout(std::istream& file, OpeningLayout& layout);

struct GroupMaterial {
    const int64_t* z;             // accepted fold response, [position][A digit][coefficient]
    const int8_t* e;              // D-role input digits, in this group's canonical span
    CommitmentView commitment;  // A/B images and the retained F chain
    const uint64_t* consistency_quotient{};
    const uint64_t* a_quotients{};
};

struct ScheduledWitness;
cudaError_t prepare_scheduled_witness(ScheduledWitness** plan, const OpeningLevelLayout& level,
                                      const GroupMaterial* groups, unsigned group_count,
                                      OpeningMaterialView opening, cudaStream_t stream);
// Attach the witness and the RHS views. Existing stage and commitment inputs
// remain caller owned; the layout controls the live length and challenge widths.
void bind_scheduled_witness(const ScheduledWitness* plan, RecursiveFoldInput& input);
void free_scheduled_witness(ScheduledWitness* plan);

struct ScheduledFoldInput {
    const GroupMaterial* groups; // one device-material descriptor per layout group
    OpeningMaterialView opening;
    CommitmentPlan* successor;
    unsigned terminal_tail_fields;
    LiftedRelationInput lifted{};
    ReducedRelationInput reduced{};
    const uint64_t* shared_matrix{}; // Stage 3 reads the selected setup prefix from this allocation
};

struct ScheduledFold;
cudaError_t prepare_scheduled_fold(ScheduledFold** plan, const OpeningLevelLayout& level,
                                  const ScheduledFoldInput& input, WitnessBindingRecords* binding,
                                  cudaStream_t stream);
void bind_scheduled_fold(const ScheduledFold* plan, OpeningLevel& level);
void free_scheduled_fold(ScheduledFold* plan);

// Exact clear-transcript messages preceding a coefficient-packing relation.
struct PackingBinding {
    const Duplex* previous{};        // recursive levels only
    const uint64_t* preamble{};     // root: session, framed descriptor and digest
    unsigned preamble_words{};
    const Ext* points[2]{};
    const Ext* values[2]{};         // expected public or predecessor openings
    unsigned variables[2]{}, groups{};
    const Ext* openings{};          // packed scalar closing each claim
    const unsigned* success[2]{};
    const unsigned* predecessor_success{};
    const uint8_t* digest_prefix{};
    unsigned digest_prefix_bytes{};
    const uint64_t* root_payload{};
    size_t root_payload_fields{};
};

struct ScheduledOpeningLevel {
    ScheduledFoldInput material;
    OpeningLevel execution; // fold search and proof buffers
    OpeningMaterialPlan* opening_material{};
    int8_t* opening_digits{}; // D columns concatenated in relation-group order
    size_t opening_digit_count{};
    const PackingPlan* const* packing{}; // one producer per quotient-lift group
    const EorPlan* eor{};
    EvaluationTraceRows trace{};
    PackingBinding binding{};
};

struct ScheduledOpening;
cudaError_t build_scheduled_opening(ScheduledOpening** plan, const OpeningLayout& layout,
                                   const ScheduledOpeningLevel* levels, unsigned count,
                                   unsigned grind_blocks, cudaStream_t stream, bool profile = false);
const AkitaOpeningPlan* scheduled_opening_graph(const ScheduledOpening* plan);
void free_scheduled_opening(ScheduledOpening* plan);

} // namespace akita_cuda

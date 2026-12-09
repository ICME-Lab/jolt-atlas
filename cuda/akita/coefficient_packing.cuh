#pragma once

#include "fold_response.cuh"
#include "sumcheck.cuh"

namespace akita_cuda {

// Clear single-claim coefficient-packing source. Packed input is the
// canonical signed digit table, without ring-subfield projection.
struct PackingInput {
    const void* source;
    const Ext* point;
    size_t live;
    unsigned variables, degree, subring, positions, blocks;
    unsigned digit_bits{}; // zero for canonical base-field coefficients
    bool monomial{};
    const unsigned* prior_success{};
    unsigned onehot_k{};
};

struct PackingPlan;
struct PackingWeights {
    const Ext* positions; // [position][low-index]
    const Ext* tail;
    const Ext* blocks;
};
cudaError_t prepare_packing(PackingPlan** plan, PackingInput input, uint64_t* partials,
                            Ext* opening, unsigned* success);
PackingWeights packing_weights(const PackingPlan* plan);
size_t packing_digit_count(const PackingPlan* plan, unsigned digit_planes);
cudaError_t record_packing(const PackingPlan* plan, cudaStream_t stream);
// terms are the accepted challenges embedded in the ambient A ring;
// reduced and quotient each have two planes of subring coefficients.
cudaError_t record_packing_fold(const PackingPlan* plan, const FoldTerm* terms, unsigned weight,
                                 const unsigned* accepted, uint64_t* reduced, uint64_t* quotient,
                                 cudaStream_t stream);
// D-role input in [partial block][D subcolumn][digit plane][coefficient]
// order. Supply blocks * 2 * subring * digit_planes output coefficients.
cudaError_t record_packing_digits(const PackingPlan* plan, unsigned degree, unsigned digit_planes,
                                   unsigned digit_bits, int8_t* output, cudaStream_t stream);
void free_packing(PackingPlan* plan);

} // namespace akita_cuda

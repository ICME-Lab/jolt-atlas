#pragma once

#include "commitment.cuh"
#include "fold_response.cuh"

namespace akita_cuda {

// Quotient-lift A row: high(sum c_i * A_i) - high(A * z).
// A_i is the retained inner image in [block][row][coefficient] order.
struct InnerQuotientPlan;
cudaError_t prepare_inner_quotient(InnerQuotientPlan** plan, CommitmentMatrix matrix, unsigned blocks,
                                    unsigned z_bound, unsigned weight, cudaStream_t stream);
cudaError_t record_inner_quotient(const InnerQuotientPlan* plan, const uint64_t* inner_image,
                                  const FoldTerm* challenges, const int64_t* response,
                                  uint64_t* quotient, cudaStream_t stream);
void free_inner_quotient(InnerQuotientPlan* plan);

} // namespace akita_cuda

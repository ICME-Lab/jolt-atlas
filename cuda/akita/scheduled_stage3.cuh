#pragma once

#include "commitment_handoff.cuh"
#include "stage3.cuh"

namespace akita_cuda {

struct OpeningLevelLayout;
struct ScheduledStage3;

cudaError_t prepare_scheduled_stage3(ScheduledStage3** plan, const OpeningLevelLayout& level,
                                     const uint64_t* shared_matrix, const WitnessBindingRecords* binding,
                                     cudaStream_t stream);
Stage3Setup scheduled_stage3_view(const ScheduledStage3* plan);
cudaError_t record_scheduled_stage3(const ScheduledStage3* plan, const Stage2Records* stage2,
                                    Ext* weights, cudaStream_t stream);
void free_scheduled_stage3(ScheduledStage3* plan);

} // namespace akita_cuda

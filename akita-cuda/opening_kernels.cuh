#pragma once

#include "opening.cuh"

namespace akita_cuda {

cudaError_t prepare_stage1_range(Stage1Plan** plan, Stage1Input input);
cudaError_t record_stage1_range(Stage1Plan* plan, Stage1Input input,
                               Stage1Output output, cudaStream_t stream);
cudaError_t prepare_stage1_tree(Stage1TreePlan** plan, Stage1TreeInput input, unsigned max_lanes);
cudaError_t record_stage1_tree(Stage1TreePlan* plan, Stage1TreeInput input,
                              Stage1TreeOutput output, cudaStream_t stream);

struct PhysicalPlan;
cudaError_t build_physical(PhysicalPlan** plan, Stage1Input witness, PhysicalSchedule schedule);
cudaError_t record_physical(const PhysicalPlan* plan, cudaStream_t stream);
const Ext* physical_response(const PhysicalPlan* plan);
const ExactNorm* physical_norm(const PhysicalPlan* plan);
void free_physical(PhysicalPlan* plan);

struct GrindWork {
    Duplex transcript;
    unsigned long long best;
    unsigned found;
};
cudaError_t record_grind(Duplex* transcript, unsigned bits, unsigned blocks, GrindWork* work,
                         uint64_t* nonce, unsigned* success, cudaStream_t stream);

}  // namespace akita_cuda

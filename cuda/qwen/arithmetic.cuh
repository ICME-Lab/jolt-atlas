#pragma once

#include "layer.cuh"
#include "native.cuh"

namespace qwen_cuda {

// Dense group inputs, registered weights and output in public statement order.
struct ArithmeticSources {
    const int32_t* dense[3];
    size_t lengths[3];
    const uint8_t* selector_keys;
    const NativeDigits* native;
    const int32_t* projection[7]{};
};

struct ModelClaim {
    size_t group;
    ClaimForm form;
    const Ext* value;
};

struct ArithmeticPlan;
cudaError_t prepare_arithmetic(ArithmeticPlan** result, std::istream& input, ArithmeticSources sources,
                              akita_cuda::Duplex* transcript, unsigned* valid);
cudaError_t prepare_projections(ArithmeticPlan* plan, std::istream& input, ArithmeticSources sources);
size_t projection_proof_bytes(const ArithmeticPlan* plan);
cudaError_t append_projections(ArithmeticPlan* plan, uint8_t*& proof, std::vector<LayerStep>& steps,
                               std::vector<ModelClaim>& claims);
cudaError_t append_virtual_projections(ArithmeticPlan* plan, uint8_t*& proof,
                                       std::vector<LayerStep>& steps, std::vector<ModelClaim>& claims);
size_t arithmetic_proof_bytes(const ArithmeticPlan* plan);
cudaError_t append_arithmetic(ArithmeticPlan* plan, uint8_t* proof, std::vector<LayerStep>& steps,
                              std::vector<ModelClaim>& claims);
// Both functions append the steps in v16 transcript order. The provided
// proof pointer advances by exactly the bytes appended.
cudaError_t append_output_digits(ArithmeticPlan* plan, const ArithmeticSources& sources, uint8_t*& proof,
                                 std::vector<LayerStep>& steps, std::vector<ModelClaim>& claims);

cudaError_t append_dense_openings(ArithmeticPlan* plan, const NativeSources& sources,
                                 const akita_cuda::OpeningRootGroup* dense, const unsigned* variables,
                                 uint8_t*& proof, std::vector<LayerStep>& steps,
                                 const std::vector<ModelClaim>& claims);
struct ShoutClaim {
    size_t start, rows;
    const Ext *row_point, *lanes, *value;
};

struct NonlinearPlan;
cudaError_t prepare_nonlinear(NonlinearPlan** result, ArithmeticPlan* owner, std::istream& input,
                              const ArithmeticSources& sources, ForwardShape shape, ForwardInput model,
                              ForwardTrace trace);
size_t shifted_score_proof_bytes(const NonlinearPlan* plan);
size_t exponent_lookup_proof_bytes(const NonlinearPlan* plan);
cudaError_t append_shifted_scores(NonlinearPlan* plan, uint8_t*& proof, std::vector<LayerStep>& steps,
                                  std::vector<ModelClaim>& claims);
cudaError_t append_exponent_lookup(NonlinearPlan* plan, uint8_t*& proof, std::vector<LayerStep>& steps,
                                   std::vector<ModelClaim>& claims, std::vector<ShoutClaim>& lookups);
size_t attention_proof_bytes(const NonlinearPlan* plan);
size_t silu_proof_bytes(const NonlinearPlan* plan);
cudaError_t append_attention(NonlinearPlan* plan, uint8_t*& proof, std::vector<LayerStep>& steps,
                             std::vector<ModelClaim>& claims);
cudaError_t append_silu(NonlinearPlan* plan, uint8_t*& proof, std::vector<LayerStep>& steps,
                        std::vector<ModelClaim>& claims, std::vector<ShoutClaim>& lookups);
void free_nonlinear(NonlinearPlan* plan);
cudaError_t append_shout(ArithmeticPlan* plan, const ArithmeticSources& sources,
                         const akita_cuda::OpeningRootGroup* shards, const unsigned* variables,
                         unsigned shard_count, size_t address_rows, unsigned address_chunks,
                         const std::vector<ShoutClaim>& lookups, uint8_t*& proof,
                         std::vector<LayerStep>& steps, std::vector<ModelClaim>& remaining,
                         uint64_t* timing = nullptr);
void free_arithmetic(ArithmeticPlan* plan);

} // namespace qwen_cuda

# World BitZ CUDA GKR

The CUDA stage starts with the packed bit table, row images and the World transcript after the column point has been sampled. It outputs the GKR field-element records and the factored claim for the post-GKR sumcheck. It uses the World BitZ coordinate order and skips GKR PoW.

The caller places the column point in the first `column_log` entries of `Inputs::prefix->point` in low bit order. `ShakeState` contains the ongoing SHAKE128 absorbing state, squeeze reader and byte offsets. At this stage every squeeze is a whole field element. The output arrays contain `message_count(row_log, column_log)` field elements, one row weight per row, one column weight per column, and one target. All of those buffers are device allocations. The caller synchronizes before reusing a plan on another stream or destroying it.

- The SHAKE state and the next round's challenge remain on the GPU. Graph replay resets from the supplied prefix.
- Leaves and layers 1 and 2 use packed 4-bit patterns. Leaf and layer 1 weights are accumulated by pattern before multiplication. The shared upper-layer arena becomes the folded-child arena once the upper layers have been consumed.
- In a dense round, each thread folds both pairs that contribute to the next coefficient. Split equality weights retain the inner sums and the common outer multiplier. The per-thread last products remain wide until the block reduction.
- In the tail, one block finishes the layer and produces the next layer's point. The pair cutoff is a scheduling parameter.

The field header is unmodified from [Flock d5050a6](https://github.com/succinctlabs/flock/blob/d5050a6baaccec3270c0609dd74c9f8d75dd5f24/cuda-ghash/f128.cuh). The GPU round dependency follows [Requant's captured sumcheck](https://github.com/requant-network/gpu-zk-research/blob/65dd7c00496e50356b05f387313592536882f0ad/cuda/binary_graph.cu). The stage uses one-round fold/message fusion. The two-round lookahead variant is not implemented.

On a CUDA 13.3 system, build for the target GPU, for example `make CUDA_ARCH=sm_120` for an RTX 5090. The benchmark takes row and column logarithms, replay count, and the tail cutoff. It times graph replays from tree construction through factored-claim generation with dense synthetic bits. Setup, initial column work and verifier time are outside this measurement.

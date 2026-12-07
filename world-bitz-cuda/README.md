# World BitZ CUDA GKR

The CUDA stage starts with the packed bit table, row images and the World transcript after the column point has been sampled. It outputs the GKR field-element records and the factored claim for the post-GKR sumcheck. It uses the World BitZ coordinate order and skips GKR PoW.

The caller places the column point in the first `column_log` entries of `Inputs::prefix->point` in low bit order. `ShakeState` contains the ongoing SHAKE128 absorbing state, squeeze reader and byte offsets. At this stage every squeeze is a whole field element. The output arrays contain `message_count(row_log, column_log)` field elements, one row weight per row, one column weight per column, and one target. All of those buffers are device allocations. The caller synchronizes before reusing a plan on another stream or destroying it.

- The SHAKE state and the next round's challenge remain on the GPU. Graph replay resets from the supplied prefix.
- Leaves and layers 1 and 2 use packed 4-bit patterns. Leaf and layer 1 weights are accumulated by pattern before multiplication. The shared upper-layer arena becomes the folded-child arena once the upper layers have been consumed.
- Large dense rounds use Flock's two-round lookahead. One load computes the current message and the following message at challenge values 0, 1 and infinity. On-device SHAKE128 supplies the first challenge before quadratic interpolation and the second transcript write. Both challenges are bound together during the next array pass.
- The single-round path keeps the block reduction, message write and next challenge generation on the device, following Requant's graph design. The tail finishes each layer in one block. Both paths can consume the last two challenges directly when switching from lookahead.

Sources are [Flock field arithmetic](https://github.com/succinctlabs/flock/blob/d5050a6baaccec3270c0609dd74c9f8d75dd5f24/cuda-ghash/f128.cuh), [Flock's eight-product lookahead](https://github.com/succinctlabs/flock/blob/01bb0d458ce0c2bfcaa7ea341bea7334899675e9/cuda-ghash/zerocheck_tail.cuh#L429-L469), and [Requant's graph round](https://github.com/requant-network/gpu-zk-research/blob/65dd7c00496e50356b05f387313592536882f0ad/cuda/binary_graph.cu). The lookahead uses World's split equality weights, coordinate order and two-value message encoding.

## Benchmark and verifier

On a CUDA system, build for the target GPU. For an RTX 5090 use `make CUDA_ARCH=sm_120`. The benchmark takes row and column logarithms, optional replay count, tail cutoff, and lookahead cutoff. The default tail and lookahead cutoffs are 1024 and 8192, respectively. A lookahead cutoff of zero disables it for an A/B comparison. Timing covers graph replays from tree construction to the factored claim. Input setup, final readback and verifier time are outside this measurement.

To verify the CUDA output on synthetic dense inputs, use the World BitZ checkout at `../world-bitz-cpu/.upstream` (commit `266d87fa36328be31482acafd64a14dde6c862d4`). The oracle invokes World's `gpgkr_verify` with `Bits100`, which has zero GKR grinding bits. It independently derives the root claim from the input and checks the final leaf claim and exported target against the same input.

```sh
cargo run --release --manifest-path oracle/Cargo.toml -- prepare gkr.prefix
./gkr-bench 10 12 20 1024 8192 gkr.prefix lookahead.proof
./gkr-bench 10 12 20 1024 0 gkr.prefix single.proof
cargo run --release --manifest-path oracle/Cargo.toml -- verify lookahead.proof
cmp lookahead.proof single.proof
```

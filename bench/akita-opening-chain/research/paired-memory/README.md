# Earlier folding in the paired producer

[I0221](../../../../research/intents/I0221-paired-memory.md) replays the bottom two shifted-product checkpoints from words. A sixteen-word tile gives the first message at one level and both leading messages at the next. [The identities](../../../../research/Akita/PairedMemory.lean) apply separately to each tile. The result arrives one round later in both cases. Only the prover uses this choice.

Apply `python3 -B prepare.py "$DIRECT/gpu" "$BUILD/gpu"` to the [direct-bins](../direct-bins/README.md) producer. Keep the original direct check binary and its three schedule files. Build with the Metal linkage in [split-checks](../split-checks/README.md). Set AKITA_TWIN_RESTORE only for proof generation. The options keep, top and large select the materialized implementation, streaming at 2²⁹ paired factors, or streaming at both 2²⁸ and 2²⁹. Neither shift nor transcript depends on this selection.

The streamed_checkpoints unit test compares messages, challenges, both folded columns and the updated claim with dense arithmetic for 1, 2 and 4 panels, two data sizes and three choices of the second entering coordinate. The request comparisons also require identical public bytes. The simple memory formula covers just the restored vector and its successor. Measured footprint includes other live data and memory retained by the allocator.

To reproduce the [completed rotation](../../../../research/observations/O0075-paired-memory.md), run `python3 -B rotation.py "$ROOT" "$BUILD" "$PROFILES" "$DIRECT_TRIALS/w1g1-direct-120/p1001/public" "$TRIALS" "$OUT"` with fresh trial and output directories.

Extract the cumulative process watermarks with `python3 -B peaks.py "$TRIALS" "$OUT"`. The second block overlapped a build. Use the first and third blocks for the two local timing checks.

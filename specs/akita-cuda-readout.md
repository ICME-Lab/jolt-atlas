# CUDA pricing of the complete vocabulary proof

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-17 |
| Status | proposed |
| PR | |
| Depends on | [Vocabulary proof](akita-vocabulary-proof.md) |
| Supersedes | — |

## Summary

On one RunPod Secure H100 compare the direct, dyadic and fixed proofs of the same ordered vocabulary queries. Move the large application reductions to CUDA. Measure how much of each path remains on the CPU, including the native Akita opening.

## Intent

### Goal

Locate the operation that limits throughput on the intended device. Preserve every message and verify complete proof packets on the original statement. Treat the relative speed as evidence only for the measured device coverage.

### Invariants

- Reuse all integer, statement, timing and verification boundaries from the [public readout](akita-vocabulary-proof.md). Use the same column order, independent transcript and exact policy on every target. Preserve the x=0 convention and the order of all challenges. Changing the host/device cut must leave the result identical.
- Measure actual work on GPU. Include transfers and synchronizations on the critical path. Keep device setup, static registration, the per-request author, native opening and reader costs distinct. Compare individual and grouped methods under matching device coverage.
- Require the original reader and external packet digests for every timed result. Archive compact per-trial records and a complete representative packet for a local reader check. Keep private statements and raw proofs outside Git.
- Use the approved single Secure H100 HBM3, existing 300 GB Network Volume and cumulative budget with the established stop and automatic deletion after 20 minutes idle. Recheck the exact volume and independent guard before create or start. Do not modify the existing Maverick cache. Keep executables off the shared volume. Stop on collection even after errors.

### Non-goals

This is an isolated application study. No new PCS parameter, verification method, transcript, full model proof, privacy argument or production speed prediction. A remaining CPU bottleneck is a reportable result.

## Evaluation

### Acceptance criteria

- [x] Check the coefficient folds, grid alternatives and physical addressing at the original field and shape. Verify arithmetic and cross-build before obtaining a worker.
- [x] Check the mounted volume and confirmed GPU, quote the actual bound, compare full packets and independently check a returned one. Recompute true raw scores, direct exceptions and all verified decisions at the same four complete histories.
- [x] Rotate paired CUDA trials on the same worker. Separate actual hardware work, wall time, warm latency, byte counts, memory and setup. Retain regressions and record any missing coverage or unsuccessful run.
- [x] Reconcile the controller, provider receipts and remaining guarded balance. Confirm stop or deletion and retained Network Volume.

### Testing strategy

Use the original verifier and unmodified ordered-prefix replay. Test signed extremes and reduction identities, compile SM90 PTX locally and use the original deterministic Rust build at the signed registration. Check complete packet digests across devices and actual independent verification. Test monitor transitions without billing. Run the workspace checks for integration separately.

### Performance

Start with identical large operations on GPU and a measured host cut for the short parts. Warm the device outside the measured interval and include transfers required for each request. Compare relative cost of the product and dense score reduction as well as total time. Record device allocations alongside process peak host memory.

## Design

### Architecture

Build an isolated Linux experiment in bench/akita-opening-chain/research/cuda-readout. Reuse the existing Rust reader, signed registration and native CPU opening. Run projection and bulk finite-field work on CUDA. Exchange only the required stage data and retain the exact challenge-dependent reductions. Use the original grouped fp64 field implementation. Build on the local machine before transfer. The remote worker uses only an integrity-checked input bundle, the verified mounted data and the container runtime.

### Alternatives considered

Synthetic independent clocks cannot account for challenge stalls, reader work and public data. A new device-only transcript or a new opening changes several costs at once. First keep the same proof. Revisit the device cut or the mathematical layout in response to the measured limits.

## Documentation

Record the assumptions, reproduction steps, proof boundaries, device evidence and measured limits with the corresponding exploration graph nodes.

## Execution

Prepare the full program and inputs, verify the local rotation, collect remote trials within the guarded interval, validate the returned artifacts, account for the resource and assess the next construction.

## References

[CUDA comparisons](../research/intents/I0566-cuda-readout.md), [original statement](../research/intents/I0565-vocabulary-proof.md), [device product](../research/intents/I0200-cuda-leaves.md), [volume](../bench/akita-opening-chain/research/volume/README.md).

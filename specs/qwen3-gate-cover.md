# Compare a sparse Gate cover and a public fraction tree

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-18 |
| Status | implemented |
| PR | |
| Depends on | [Committed counts](qwen3-count-planes.md) |
| Supersedes | — |

## Summary

A 1,001-prediction proof now carries 216,338 bytes of sorted Gate values and the independent verifier still spends about 78 ms on weighted lookup. Public addresses with honest weight zero allow a shorter description of that set. Measure the cost of checking the extra addresses directly and through one further public reduction.

## Intent

### Goal

Compare staged CUDA and Rust variants of the Qwen3-0.6B once24 proof. Use the exact family k as control, family l for an aligned cover and family m for the same cover with one public fraction tree per lane.

### Invariants

- Keep the supplied prompt and every prediction, model pin, integer arithmetic, full signed Gate keys, label rules, tied embeddings, rankings, stopping checks, three Akita sources, range counts and accepted reports unchanged. This separate package does not change atlas-trace, its integer and padding contract or the ONNX op surface.
- The cover is fixed by the shared prefix before the dependent draws. The reader checks power, shape, count, canonical gaps, endpoints, expansion and uniqueness independently. The largest key is inclusive. Any legal public superset works. Preserve the singleton fallback for every old shape. Check every live pole and use zero weights at inactive positions in the public tree.
- Bind every reported public column evaluation before the 25 independent coefficients. Reconstruct the label total and check both public tree terminal values. Recover the 200 histogram limbs at the original 18-variable point. Preserve the order of all later reads. Reject malformed input, inconsistent openings and changed transcripts. A valid evaluation may record a mismatch and strict verification must reject it.
- Use separate application and pair domains for each variant. After preparation all proving including cover selection, commitments, Fiat–Shamir, packing and the optional reduction runs on the device. CPU activity during the measurement is restricted to request transfer, launches, completion and packet return.

### Non-Goals

No quantization change, replacement of the released protocol, new trust assumption, generalized codec, publication, privacy claim, whole-system security certification or change to the other model studies.

## Evaluation

### Acceptance Criteria

- [x] Formalize the exact cover, unused-key property, conditional projection bound, terminal contraction and pole checks. Build in Lean, inspect dependencies and audit axioms. Check the independent offline readback on all 18 archived requests.
- [x] Stage k, l and m independently. Check both signed endpoints, the last singleton, holes, empty and truncated tails, bad tags, padding and capacity. Check direct against tree formulas on small examples including zero weights, partial blocks, both plateaus and nontrivial masks. Run the staged Rust checks.
- [x] On one guarded H100 session compare both vector orders, original and paired lanes, all seven heights, mismatches, changed schedules, malformed requests and freshly generated inconsistent certificates. Check control digests, lane agreement, rejection across domains and the full byte equation allowing for native openings.
- [x] Reconcile emitted elements, challenge frames, root and terminal price changes against independent logs for all profiles. State the remaining assumptions. Include the extra live keys and the independent tree obligation.
- [x] Record hardware, volume reads, preparation, peak reservation, warm transfer-inclusive proof time, raw length and independent reader time. Retain runnable artifacts with instructions for the verified alternative. A negative performance result is valid evidence.

### Testing Strategy

Use the pinned standalone package, warning-denied Clippy, rustfmt and nextest. Ordinary top-level Rust CI covers the independent workspace. The CUDA authors, staged readers, model-specific faults and Lean checks require the separate reproduction commands. Compare every returned proof with a separate Rust reader. Generate inconsistencies before recomputing the transcript. Keep the mounted network volume, idle guard and cumulative compute and storage budget.

### Performance

Use the existing public 1,001-target request with at least five retained H100 repetitions per arm after warmup and reverse order across blocks. Keep shape and setup separate. Time the independent macOS reader with three workers after registration. Report additional fields per lane and the shared-prefix change separately. Include the original single-lane and paired alternatives and the 151-target top-twenty example. Interpret timings only within their device and session.

## Design

### Architecture

Use the staging chain in bench/akita-opening-chain/research/qwen3-row-cost. In device/advice.cuh derive the largest feasible block exponent 0 through 17 at the old core from the sorted unique ranks. Encode the original core in units of 2¹⁷, exponent and block count in the header used by the offline check. Keep sorted block numbers in the existing bounded scratch and derive the full key in device/lookup.cuh. Recompute count and capacity before using the alphabet in src/dictionary.rs. Share only the prefix and original trace across the two lanes.

For family m add a depth-23 fraction tree after the public table product, with weights from the newly drawn tags times the original low equality vector. Reuse the mixed tree code. Reclaim the product scratch first and bound allocations at the shortest input. Compute key and weight evaluations from equality prefixes, block starts and the truncated last range. Sum the registered label runs directly. Keep the late signed evaluation at the previous point. Update the framing in advice.cuh, transcript.cuh and device.rs and extend accounting and fault programs in the benchmark tree.

### Alternatives Considered

A larger fixed core can lose previously admissible tails. An adaptive core plus width offers a few additional kilobytes on the long request but adds a second data-dependent parameter. Keep the old core. A direct scan avoids an extra sumcheck. Compare that control with a tree that can make the larger live dictionary cheaper for the reader.

## Documentation

Provide graph links, run commands, measured tradeoffs, control digests and limitations. Preserve prior run recipes.

## Execution

First check the arithmetic, then stage the codec and optional terminal in separate patches. Verify both readers and prepare the budgeted session before provisioning. Collect and verify every proof and reprice all draws. Retain measurements, tests and kit instructions. Do not store the model in Git.

## References

See [O0334](../research/observations/O0334-count-planes.md), [the cover](../research/intents/I0630-gate-cover.md), [the public terminal](../research/intents/I0631-public-fractions.md), [the earlier scalar check](../research/intents/I0220-direct-bins.md) and [the active work assumptions](../research/observations/O0312-work-factor.md).

See [the measured comparison and limits](../research/observations/O0340-gate-cover.md).

# Inference precision and Akita proof time

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-16 |
| Status | proposed |
| PR | |
| Depends on | [Common mass](akita-common-mass.md) |
| Supersedes | — |

## Summary

How much of the cost of proving the attention projection can be saved by accepting some inference error? Test [mixed radix rounding](../research/intents/I0442-coupled-rounding.md) on fixed complete token sequences. Quantization and rounding can both change the predictions. Report the price of each change and the corresponding proof cost.

## Intent

### Goal

Compare ordinary rounding and shared 16-bit words at different probability and output-weight scales using the same public operator, full causal attention and a common native Akita verifier. Track the loss relative to the original BF16 model. Treat the [tolerances](../research/intents/I0432-quality-time.md) as illustrative.

### Invariants

- Hash the prompt and full target separately. Preserve all 64 sequences from the fixed panel, every prediction through the last supplied token, every head, layer and causal key, and the integer trajectory of each declared model. Use no reference correctness filter. Include an isolated 20 versus 10 probability bit comparison with the same Q12 output matrix. Both variants use the original checkpoint directly for their weights. Other fixed-point scales are separate treatments.
- Reuse the full-history g26 rule and the integer mass algorithm at K=1. Check each registered probability table, threshold, shift and projected output. Reject an invalid address or accumulator envelope. Apply the short lift to the scaled numerator, including any left shift needed for the selected packing. Keep output magnitudes within 2²³. Claims are exact for the selected model. Changing it must change the public binding.
- Split the virtual and final digits into separate product trees under common poles. Verify canonical residue paths, exact support, predecessor slack, public counts, the two-term centered final query and the two-limb shift. Preserve the order of the [common-mass proof](../research/intents/I0436-virtual-mass.md), including fresh independent projections, commitment before poles and explicit catalog pins. Bind every dependent field message before testing it. Use distinct transcript sites. Reject zero denominators and malformed packets.
- Keep the [production trace contract](../crates/atlas-trace/src/lib.rs) unchanged. Only the offline research program uses this arithmetic, its verifier and its signed Akita catalogs. No ONNX op or production circuit reads the files.

### Non-goals

This is an attention-stage proof with public Q, K, V, output weights and projected outputs. No assertion of full inference binding, private weights, zero knowledge or cryptographic production readiness. Teacher-forced quality does not assert that any procedure sampled the supplied response. The timing excludes preprocessing and model execution outside this boundary.

## Evaluation

### Acceptance criteria

- [ ] Establish existence, uniqueness, rounding bounds, endpoint contraction and the local integer lift for the block rule, including signed inputs. Check axioms in Lean.
- [ ] Report per-request BF16 comparisons and paired uncertainty on the complete panel, nearest controls for changes in the rounding rule, empirical edge disagreements and any invalid trajectories. Preserve the reference task panel separately from timing.
- [ ] Produce and independently verify native proofs for matched inputs at 32, 24 and 20 discarded bits or record a failed eligibility condition explicitly. Compare a nearest control with a coupled treatment at fixed input scales. Check all supplied stage outputs against the integer computation before publishing a time. Use all 64 requests for the primary contrast where valid.
- [ ] Test wrong public data, precision or length, corrupted range, early and late commitments, reductions and openings. Compare separable queries and mirrored shift weights against direct evaluation. Save results and reproduction instructions.

### Testing strategy

Use the isolated Rust binary's dev tests and release reader. Enumerate small radix examples and check integer, interval and field identities against independent host arithmetic. Validate the active position count on real and padded boundaries. Include CLI corruption checks, complete file digests and replay from raw fixtures. Production tests remain the workspace checks. No new op surface row or ONNX model is required.

### Performance

Measure producer and reader time on the same host with four workers, one process at a time. Include the full witness and a separate subtotal after witness preparation. Charge setup, public input handling, advice, response bytes, peak memory, product work, occurrence trees and grouped opening at their respective boundaries. Rotate treatments within matched groups. A null or negative result is informative. Never infer wall time from word counts or compare unequal response lengths as a precision gain.

## Design

### Architecture

Use [answer-proof](../bench/akita-opening-chain/research/answer-proof) for fixed requests. Under [the research bench](../bench/akita-opening-chain/research), use precision-quality for full-model inference and precision-proof for the isolated Rust driver. Take the common-quality normalization and use direct BF16 output-weight scales. Use the common-proof arithmetic, signed field codec, two-pole range and frequency reductions, exact strip schedule and trusted two-group catalogs. Pad only proof domains, with zero virtual range terms off the live rows. Use one final digit per block of one, two or four outputs. Form each layer's numerator direction in channel blocks and combine both final-digit contributions at one early opening.

### Alternatives considered

Uniform independent rounding uses two words after extension to 32 bits. It controls for decomposition and supplies a common baseline. Dropping late response tokens would change the workload. Moving to smaller exponent tables or local masks changes a second operation. Keep the table support and all causal edges fixed in this comparison.

## Documentation

Place reproducible commands and a description of the measurement boundary alongside the experiments. Retain compact tables and hashes in results. Leave model files, generated token arrays and large packets in local scratch. Record deductions and qualifications in the research graph.

## Execution

Verify mixed-radix arithmetic. Validate the catalog and table families, prepare integer fixtures and test the standalone checker. Freeze comparisons before ranking results. Verify all accepted packets independently, summarize matched effects and identify the dominant remaining work.

## References

[Quality criterion](../research/intents/I0432-quality-time.md), [fixed operator](../research/intents/I0435-common-mass.md), [compact control](../research/observations/O0167-common-proof.md), [Lean facts](../research/Akita/CoupledRounding.lean).

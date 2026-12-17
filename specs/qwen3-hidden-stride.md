# Hide regular direction strides in the margin proof

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-18 |
| Status | analyzed |
| PR | |
| Depends on | [Wide words](qwen3-wide-words.md), [Gate cover](qwen3-gate-cover.md) |
| Supersedes | — |

## Summary

The Q10 direction directory costs at least three bytes per source and stage, plus exceptions. An old goal of the normalization studies was to avoid sending the scale. The current energy and mixed moment proof has two free word cells per stage and two free local products. Evaluate whether a one-byte interval can use them to move the exact stride into the existing commitment.

## Intent

### Goal

Compare family o with n on fixed Qwen3-0.6B requests. Use public affine bounds only when they certify the same first passing scale. Measure the cost of the additional channel contraction and the reduction in public bytes at every height.

### Invariants

- Preserve the registered Q10 once24 statement, direction ladder, predecessor rule, integer rounding, input, response, rank and mismatch behavior, all three Akita sources and the existing admission limits. This experiment is separate from atlas-trace, ONNX operators and the op surface.
- Bind the label, all explicit data, the full trace with index and complement and the counts before application challenges. Regenerate each interval and both bounds independently in the reader. Keep explicit rows available even if a short proof would work.
- Enforce index membership, the two margins and energy on the same row. Constrain both endpoints of the extra product with the same trace. Account for every state use, the two terminal coefficients involving the hidden stride, the half shift and all padding.
- Use distinct application, vector and paired domains. Leave only preparation, inputs, GPU launches, waits and packet transfer to the host. No host proof calculation.

### Non-Goals

No change to training, quantization or quality, other model experiments, cryptographic assumptions or the default release. No privacy, unique proof representation, full security claim or adaptive speed selector.

## Evaluation

### Acceptance Criteria

- [ ] Check Lean terms, axioms and dependencies for the index, ladder, bounds, slacks and contraction. Validate the 192 intervals over all regular strides. Account for every row in 18 archived histories and forecast each directory and scalar proof length.
- [ ] Test reader parsing and integer limits, explicit and hidden rows and high digits. Check the staged Rust build, formatting, warning-denied Clippy and tests. Compare direct and factored CUDA forms, compact and retained pairs.
- [ ] In a single guarded H100 comparison check all padded heights, both vector orders, paired reports, rank twenty, short responses, policy mismatches, canonical bytes, and cross-family rejection. Test fresh author inconsistencies including an index, complement and stride claim. Require independent verification of the full requests.
- [ ] Reconcile size changes in shared, lane and native data. Count extra messages, challenges and conditional losses. Distinguish proof time, preparation, transfers, memory and independent reader time. Keep reproducible inputs, instructions and an extracted kit check for the new path.
- [ ] Use the existing workspace fmt, Clippy and nextest jobs for the integration boundary. They do not exercise this standalone proof.

### Testing Strategy

Start from the existing staged wide application. Replay the same public requests, seeds and current policies. Compare reference digests before attributing a byte difference. Use regenerated inconsistent claims separately from mutations of serialized bytes. Run all costed work on the mounted 50 GB volume with guarded completion, automatic deletion after idle and the existing total budget.

### Performance

Use 24 prompt tokens and the complete 1001-target response. Retain at least five warm observations per arm over reversed ordered blocks with input and output transfer. Exclude registration, graph preparation, file operations and optional compression. Report paired and ordered costs separately. Read with three CPU workers after registration. A slowdown or larger packet is a valid result.

## Design

### Architecture

Stage stride after wide in bench/akita-opening-chain/research/qwen3-row-cost. In device/advice.cuh and src/trace.rs serialize the label first. Values below 64 retain two low bytes and the original jump list. Pack each remaining bit above 16 in its own plane of 128 bytes, low channel first. A label at least 64 denotes k=1+(label mod 16), parity bit 4 and interval (label−64)/32 rounded down. It needs no further public row data. Set c=L+2i and q=2ᵏ−1. Check i+j=(U−L)/2 in words 10 and 11 of the first margin strip. Use zero on the right for explicit rows.

Use two spare products in device/moments.cuh and src/moments.rs and add one axis per stage. Keep the actual scale in the mixed moment. For a short row use the two affine cuts from F4333–F4338. Account for the change in the coefficient on Q at the right terminal. Sum the contribution of i times the combined channel form from F4339 over 64 padded stages and n times after the weight reduction. Emit the claim, 2(6+log₂ n) fields, and two endpoints before drawing two independent coefficients. Insert their linear reads into the trace reduction in device/linear.cuh and src/linear.rs. Use zero on explicit and padded cells for this last product. Keep all other evaluations and the order of openings.

### Alternatives Considered

Constant cuts and single intervals need more fallbacks. Sending only a band without parity leaves the floor nonlinear. Adding two full trace planes is unnecessary because 57 first-strip positions have room. Independent products for state and energy duplicate the opening of the index. Keeping a public stride and packing only the high planes remains useful on short or exceptional histories.

## Documentation

Give the exact staging order and proof domains, packet arithmetic, assurance boundary, counterexamples, controls and reader commands. Separate observed times from predictions.

## Execution

Check [the theory](../research/Akita/HiddenStride.lean) and offline panel before staging. Build and test locally before a guarded lease. Verify the downloaded packets and summarize matched timings, raw lengths and differences. Keep weights and credentials outside Git.

## References

See [the question](../research/intents/I0636-hidden-stride.md), [the replay](../research/observations/O0343-hidden-stride.md), [the control](../research/observations/O0342-merged-words.md) and [conditional work factors](../research/observations/O0312-work-factor.md).

# Measure a committed range histogram in the CUDA inference proof

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-18 |
| Status | proposed |
| PR | |
| Depends on | [Row costs](qwen3-row-cost.md) |
| Supersedes | — |

## Summary

The range histogram is still 262144 public bytes in family j on every request. Measure how much communication, CUDA time and independent reader work change when the polynomial commitment to the early trace also binds the count digits. Keep the released application and current j kit as controls. A result can inform a future release regardless of which format is faster.

## Intent

### Goal

Produce a separately staged family k CUDA author and Rust verifier for the same registered Qwen3-0.6B once24 requests, with one aggregate range comparison using the [partial histogram design](../research/intents/I0626-count-planes.md).

### Invariants

- Keep all model arithmetic, supplied histories, causal masks, policies, greedy and ordered results, stop checks, public model pins and three opening groups. Compare independently verified reports across arms and recheck request rejection. The separate package never changes atlas-trace fixed-point, rescaling, lookup or padding behavior. Review holds this boundary.
- Count each unsigned occurrence including all original padding, after the coarse word writes. Count digits use the entire physical time axis and never add new range occurrences. The shape audit, matched accepted runs and injected discrepancies test this split.
- A prover must bind all digits, high terms, the request and the early trace before the four challenge elements. Require both products, their full descents and the two-term coefficient projection in the same trace opening. Check the number and order of draws from independent logs. Review the link to the common source, the conditional degree calculation and any change to the Fiat–Shamir accounting.
- The short bitmap has exactly 65536 markers and must satisfy both integer mass bounds. Reject truncation, added suffixes, reordered formats and incompatible verification profiles. Exercise canonical boundary cases and both lanes. A valid evaluation may report a disagreement. Strict verification must reject it.
- After graph setup only token upload, captured launches, final transfer and completion checks occur on the CPU. The device calculates the full proof including Fiat–Shamir, prefix and opening bytes. Review the replay scheduler and retain H100 phase logs.

### Non-Goals

No inference quantization change, ONNX integration, generalized histogram library, automatic migration of readers, release replacement, new PCS, privacy claim or unconditional cryptographic security estimate.

## Evaluation

### Acceptance Criteria

- [x] Derive and check the seven padded capacities, high count rule, conditional two-pair risk, total mass and terminal identity. Record Lean builds, dependencies and axiom checks.
- [x] Build a clean staged reader with the pinned tools. Exercise the smallest and largest high counts, full last bit, missing or surplus markers, inadmissible masses and all seven layouts. Reject a change to the table products or an inconsistency between committed digits and the count descent even on regenerated messages.
- [x] Compare the matched original, vector and paired GPU examples with the independent j reader reports. Exercise all seven heights, incomplete live groups, strict mismatches, malformed requests and both short and full tables. Reject altered prefix, application, native opening and boundaries. Confirm the first paired lane at the matching standalone input.
- [x] Account for byte deltas exactly outside variable native openings. Reconcile challenge frames and conditional prices, including the vector root interpolation, dummy degree, short public factors, changed depth and complete trace endpoints. Preserve raw numbers for independent reproduction.
- [x] Compare setup, measured reserve, warm device time including transfer, proof bytes and separate reader timing. Include at least five retained H100 vector replays per arm of the 1,001-prediction public request. A regression is an acceptable measurement. Retain a usable local kit when the comparison passes.

### Testing Strategy

Use the local staged package in isolation. Apply rustfmt, warning-denied Clippy and nextest there. Use the ordinary top-level CI checks from AGENTS.md before final handoff. Benchmark-only patches, GPU runs and Lean are checked by their named reproduction commands and review outside ordinary workspace CI. Check a synthetic extreme histogram that cannot arise in a convenient language prompt. Use the frozen public data and compare verified decisions, excluding private weights from Git. Keep the H100 Network Volume, existing budget and automatic idle handling.

### Performance

Measure one H100 HBM3 program per variant after the same model setup. Alternate blocks or reverse order and discard warmups. Keep correctness checks separate from timings. Specify reader hardware, threads and repeats. Track the root vector, sixteen product levels, paired suffix duplication, signed-plane expansion and variable Akita openings. Quantify limits of the observed comparisons with the samples.

## Design

### Architecture

Start from the staged family j in bench/akita-opening-chain/research/qwen3-row-cost. In device/advice.cuh populate raw count planes after source words and before the trace commitment. Keep their data valid through both suffixes. In device/sumcheck.cuh and src/gkr.rs descend the full 2b affine forest. Use an ordinary cubic message for the initial vector round. The previous sibling optimization assumes only two roots. Use independent application domains and a combined draw of four for the two comparisons. Keep both copies to the leaves.

In src/ranges.rs compute public upper products in the extension field and check both totals without dividing, including when a key is zero. Use wide exponents. Register the terminal read with Linear and generate its coefficients on the device. Extend the counts of signed evaluations and the compact reduction in both languages without changing the plan exponent. Derive the active plane count from the shape. Preserve the fixed 470-plane meaning of existing words. Propagate the new format through parsing, sealing, both lane initializations and the local demo.

### Alternatives Considered

Lossless transport keeps the histogram public and optional host work outside the CUDA timing. A full two-million-bit matrix does not fit the smallest commitment. Explicit bitness and mass tests can lower the polynomial degree. Compare the cost of two affine dummy trials given the existing occurrence reductions. Keep their conditional proof obligation visible.

## Documentation

Update the row cost reproduction notes, the kit instructions and the exploration graph. State the exact limits of the arithmetic and soundness arguments. Keep speculative alternatives out of the working commands.

## Execution

Check the mathematical layout and the staging recipe, implement both sides, exercise all untimed checks, run the guarded GPU comparison and verify the returned proofs. Store patches and measurements in the benchmark tree. Keep fixtures and generated builds outside version control.

## References

Use the [current GPU proof](../research/observations/O0330-priced-gaps.md), [older multiplicities](../research/observations/O0032-multiplicities.md), [Maverick table](../research/observations/O0103-binary-trace.md), [dummy digits](../research/intents/I0351-dummy-digits.md) and [work assumptions](../research/observations/O0312-work-factor.md).

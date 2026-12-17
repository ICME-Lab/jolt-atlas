# Akita weighted lookup with one occurrence tree

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-17 |
| Status | proposed |
| PR | |
| Depends on | [Qwen fold](akita-qwen-fold.md), [common mass](akita-common-mass.md) |
| Supersedes | — |

## Summary

Measure the cost of using one rational test over the full [virtual FFN](../research/observations/O0173-swiglu-proof.md). Reuse the existing Akita source and reduction boundary for an independent comparison of four protocols.

## Intent

### Goal

Determine how much time, memory and communication a different rational test saves at fixed integer arithmetic on the supplied requests. Compare the [current shared-pair control](../research/observations/O0214-quartet-proof.md), two ordinary poles mixed before building the tree, a mixture with a prime-field pole sum and a monic cubic denominator.

### Invariants

- The experiment uses [the original 64 histories](../research/observations/O0170-swiglu-quality.md), all 22956 input positions, 17375 targets and 28 layers. Keep the public v16 FFN inputs, outputs, weights, keys, virtual mode, side data, range checks, field, packing, commitments, Akita catalog and final checks. Cover all 84 occurrence blocks per proof, including padding.
- Bind the probe choice and its fresh independent parameters after the common histogram and before the fraction reductions. Reject pole hits. For a cubic choose independent uniform prime-field triples until no linear factor exists, with bounded retries and rejection on exhaustion. Use the actual prime field for upward cubic denominators. Keep the terminal evaluation over the quadratic extension.
- Use the same sumcheck conventions on every upper level. Both projected children precede the next draw. The quadratic and cubic terminal polynomials must end at the original weight and address. The expected algorithm comes from the reader command. Read all commitments, all side information, the entire reduction, the full Akita proof and end of packet.
- Keep the executable in a scratch checkout of the benchmark using pinned dependencies. No changes to ONNX inference, production APIs or established proof formats.

### Non-goals

The experiment does not verify adjacent stages or the complete language model. It does not change generation, assert identical soundness constants, prove security of Fiat–Shamir conversion or conceal public values.

## Evaluation

### Acceptance criteria

- [x] Prove the ideal conditional comparisons, upper bound for the constrained pair, coefficient and folding identities. Audit Lean axioms.
- [x] Check arithmetic against direct sums and endpoint projections with signed keys, an incomplete suffix, dense padding, zero coordinates, rejected poles and changed messages. Check sampling against independent polynomial arithmetic.
- [x] Independently verify the 137-position fixture in every mode. Reject an altered probe choice, root, high coefficients, terminal read, opening and trailing data in each new protocol.
- [x] Reproduce the reference packet for each shared proof. Match the side bytes, both commitments and range transcript across all arms. Check the communication prediction and independent reader acceptance on every request.
- [x] Rotate the four arms over all requests and report paired effects on the tree, warm author, full wall time, reader, peak RSS and bytes. Include construction of the challenges. Preserve rejected trials and explain any fallback.

### Testing strategy

Use joint algebra in Lean, isolated Rust gadget tests, a Python sampler oracle, public fixed inputs and process-separated author and reader. Verify every captured packet before counting its time. Run the repository integration checks from AGENTS.md.

### Performance

Use four Rayon workers on the same host with one benchmark process at a time. Keep the setup, source loads and writing separate from warm phase totals. Report any loss. Share no cache across arms. Treat local timings as paired diagnostics.

## Design

### Architecture

Generate a private build from the existing suffix and quartet sources. Replace just the occurrence comparison and the table kernel in virtual mode. Derive a single family of parameters per proof. At the top send both fraction children so the root and the first interpolation are available to the reader. At the last level use one projected equality sumcheck. Retain implicit padding until the remaining domain is small. Use the existing final linear reduction for the bound histogram and all public corrections.

### Alternatives considered

The independent quartet transfer saves only part of one level. A direct degree-four or degree-six merge would perform higher-degree work on the two sibling positions together. A second scale comparison would confound the arithmetic. Use a separate comparison for changed quantization.

## Documentation

Record the transcript order, sampling, assumptions, reproduction, validation and observed effects in the exploration graph. Store compact checks and CSV files. Avoid checking in model weights, working builds and packets.

## Execution

Finalize the algebra, freeze the comparison, audit the implementation against independent controls, then run the complete rotated experiment and reassess the largest remaining cost.

## References

[Mixed poles](../research/intents/I0437-mixed-poles.md), [constant suffix](../research/intents/I0451-constant-suffix.md), [cubic probe](../research/intents/I0540-cubic-probe.md), [cubic sampler](../research/intents/I0541-cubic-sampler.md).

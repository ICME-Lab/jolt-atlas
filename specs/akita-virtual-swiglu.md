# Akita proof of projected SwiGLU

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-16 |
| Status | proposed |
| PR | |
| Depends on | [Common mass](akita-common-mass.md) |
| Supersedes | — |

## Summary

[Delayed rounding and adjusted RMS gains](../research/intents/I0443-virtual-swiglu.md) permit every expanded feed-forward operand to be virtual in the committed trace. Test whether this saves time at acceptable quality. A smaller source can require a larger weighted dictionary, so measure both.

## Intent

### Goal

Evaluate original-checkpoint integer FFN alternatives on the same full responses. Independently prove and read the same selected integer MLP using a virtual weighted gate lookup and a control retaining only the activation. Use native Akita for each polynomial opening.

### Invariants

- Freeze the full [64 requests](../bench/akita-opening-chain/results/answer-proof/fixed.csv). Score every supplied target with identical context. Retain the independent generation comparison and distinguish it from conditional agreement. No timing credit for shorter text or failure.
- Use a declared precision, normalization, diagonal, gate map, cap and integer order. Keep the same g26 attention in the MLP intervention. Apply the learned gain to the original Gate and Up weights directly. Derive every integer label deterministically. Audit every effective weight, the sphere and the [registered signed envelopes](../research/observations/O0169-virtual-mlp.md). The tested proof relation starts at the normalized input and ends at the rounded Down contribution.
- Neither verifier reads the Gate, Up, activation, pre-rounded Down sum or private early opening source as trusted data. Check the exact stage, including all layers, hidden products and output digits, on fixed public normalized rows, output and registered weights. Recompute public bindings including length and mode. Both controls agree on every output. Separate the reader from the process creating the proof.
- Bind exact active geometry, alphabet including any signed exceptional keys, claimed scalar and early commitments before masks, the late histogram before both independent poles, and endpoint claims before random combinations. Reject bad support including duplicated keys, malformed frames and zero inversions. The unit direction applies only on active rows. Keep signed centering explicit on every limb and opening.
- Preserve the entire [production trace contract](../crates/atlas-trace/src/lib.rs) by isolation. The arithmetic, parser and transcript belong to the experimental research driver. There is no change to an ONNX operator or the production soundness sweep.

### Non-goals

No claim of model-linked end-to-end inference, generative acceptance, privacy of the public inputs or exceptional addresses, production security or a universal accuracy tolerance. A real workload can be ineligible and a faster schedule can lose after accounting for its auxiliary work.

## Evaluation

### Acceptance criteria

- [x] Check delayed projection, the contraction of Boolean-grid products, support and cancellation, and integer energy bounds in Lean. Verify the registered and rescaled weights in the original model.
- [x] Compare alternative FFNs against BF16 and g26 on every fixed target, plus a task-quality pilot with paired uncertainty. Report actual gate support, the side bytes needed and peak values for eligibility.
- [x] Complete native signed Akita proofs for all 28 MLPs at matched complete requests, with ordinary output rescaling and both hidden proof treatments. Independent readers must agree. Include non-dyadic lengths. Report timed matched effects with enough data to distinguish witness generation and proof savings.
- [x] Validate terminal projections, off-support behavior, signs, padding and integer arithmetic by direct checks and malicious changes to public data, commitments, reductions, counts, exceptional support or openings. Retain commands and compact results for replay.

### Testing strategy

Use deterministic NumPy integer calculations, local full-model trajectories and reference controls. Include isolated Rust dev tests, native release proofs, replay with a separate verifier, corruption tests, file digests and workspace checks. Use a registered maximum bound even when the actual outputs occupy a small interval.

### Performance

Keep hardware, process policy, positions, signed weights and outputs matched. Rotate the order. Separate registration and setup, public inputs, witness generation, range and fraction reductions, commitments, opening and verification. Report proof and auxiliary bytes, peak memory, domain padding, projected reads and the price of revealing a dynamic dictionary. Include equivocal and negative results.

## Design

### Architecture

Use [virtual-mlp](../bench/akita-opening-chain/research/virtual-mlp) for registration, swiglu-quality for trajectory tests and swiglu-proof for the standalone Rust experiment. Reuse common-proof range descent, the signed codec, paired fraction trees, native group planner and single opening over two groups. Split the hidden width into tiles. For a normalized input H, compute raw G and U by projection, apply the fixed f and round the sum of f(G) times U times Down only once.

In the virtual arm, add an independent common shift to the projected weights after binding the activation sum. Check a late histogram of extension weights and the projected label at once. The early group carries output high digits. In the control add one early activation per hidden location. Challenge the scalar key G+θA against the same table using a late count histogram. Mix its implied early reads with the weighted product read. Account for 8 signed words per extension element and 2 per count. Apply the [projection identities](../research/Akita/VirtualSwiGLU.lean) to the active axes at the actual terminal points.

### Alternatives considered

A control storing all four hidden quantities would overstate savings. One signed activation already suffices. Coarse rescaling can reduce the alphabet but can harm prediction. A low-degree polynomial activation removes the lookup at a potential cost in integer lift and extrapolation. The projected variant can use the ordinary univariate table.

## Documentation

Keep the arithmetic, authoring steps, data dependencies and verification boundary with the code. Record conditions and unmeasured obligations in the exploration graph. Keep original tensors, private tokens, working proofs and trajectory arrays out of Git.

## Execution

Establish the static bounds. Test the alternative arithmetic and its data distribution. Select a measured table geometry, verify both proof schedules, then compare the strongest eligible alternatives. Check relevant negative controls and retain evidence at each step.

## References

[Research goal](../research/intents/I0001-goal.md), [quality tradeoff](../research/intents/I0432-quality-time.md), [prior work on FFN gates](../research/intents/I0261-gate-intervals.md), [paired fraction reduction](../research/intents/I0216-two-points.md).

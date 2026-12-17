# Prove a complete Qwen3-0.6B request with Akita

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-17 |
| Status | proposed |
| PR | |
| Depends on | [Split opening](akita-split-opening.md) |
| Supersedes | — |

## Summary

Give a model registrar, prover and CPU verifier an interoperable command line for a fixed integer Qwen3-0.6B. Find out how long a real GPU prover takes to turn two supplied token sequences into one independently verifiable result. Preserve the prefill, every prediction and the selected quality point.

## Intent

### Goal

Use once24 on the pinned BF16 checkpoint. A reader with the registered public data, independently pinned model identity, expected request and proof can check every decision including disagreements. Provide a strict mode for the separate claim that the whole response follows the selected policy.

### Invariants

- Register all 28 layers, the shared input and output embedding, scales, gain and phase codes, nonlinear labels and any corrections. Use the same embedding for both boundaries. Preserve the unique original O coefficient −2432. Reject a mismatch with the trusted identity.
- Use signed nearest rounding with ties toward positive infinity. Use the exact first crossing on the 57 discrete direction grids, grouped causal attention with a 4096-unit mass and the exact radix-eight FFN triangle. Document integer bounds. Reject unsupported shapes and values. Silent fallback, wraparound and inferred padding are forbidden.
- Bind prompt, response, their split, policy, tape and full target range. Inputs end immediately before their own targets. A nonempty response of length r always costs r decisions, even after a wrong first token. A strict assertion also checks all matches and the stop or length boundary.
- Use native Akita for all polynomial commitments. Derive verifier challenges after binding the expected statement and all advice used at that stage. Validate lengths and canonical encodings and consume every byte. A model-free CPU reader must check the same relation as the CUDA author.
- Leave the ONNX trace, op surface, existing workspace and deployed proof formats intact. Keep model data and private input files out of version control. Existing GPU budget, retained volume and independent idle cleanup apply.

### Non-goals

Zero knowledge, a fairness proof for a supplied seed, a proof of the trusted BF16 registration, general ONNX execution, external publication and an audited security level are outside this first release. Count public data and document remaining trust assumptions.

## Evaluation

### Acceptance criteria

- [ ] A documented clean build and conversion from pinned source weights can register once and serve multiple requests. A reader needs no model weights, GPU, prover service or previous research scratch directories.
- [ ] Match the independent once24 reference for integer states, vocabulary leaders and all predictions on shared requests. Include a non-power-of-two request, a matching response and a disagreement before the last prediction.
- [ ] Verify an actual GPU proof in a separate process on a second platform. Reject wrong public input, changed commitments or proof messages, truncation, trailing bytes, and a false generation assertion. Include adversarial tests of the arithmetic checks before serialization.
- [ ] Record CUDA timings from token IDs through serialized proofs and independent verification, cold setup and amortization, packet and reusable material sizes, resource peaks, failure cases and host work. Verify all timed packets.

### Testing strategy

Keep small deterministic unit and rejection tests in the standalone crate and exercise the real checkpoint with documented commands. Cross-check the integer implementation against independently generated fixed histories before timing. Distinguish inference equality, protocol rejection and quality evidence. Run workspace formatting, lint and tests separately.

### Performance

Compare complete requests at specified lengths on the same H100. Report individual trials and medians for repeated shapes. Include all online work, including any transfers, advice, opening messages and proof serialization. Keep registration, cold process costs, input tokenization, interactive generation and verification separately identified. Never estimate the total by adding isolated measurements.

## Design

### Architecture

Use a standalone Rust workspace under `qwen3-proof/`, a small checkpoint converter, a versioned public registration and native Akita with the pinned dependency from the earlier proof. Keep one public request representation. Use a checked integer author as the independent control for the accelerator. Build a joint relation over the same weight tiles for prefill, projections, attention, FFN, normalization and complete ordered readout. Public advice is authenticated before testing. Fold matrix relations at common row and channel points. Compare host and device on exact outputs. Constrain numerical and proof resources explicitly.

### Alternatives considered

The older Q10 application uses a different integer procedure and policy. A readout proof alone takes the last hidden rows as supplied inputs. Replaying the network at the reader requires the full checkpoint. The connected application must address all three limitations. Prefer an explicit checked wire for a missing link over an unverified shortcut. Replace costly disclosures with authenticated reductions when the same claim can be checked.

## Documentation

Document pinned sources, installation, a minimal token example, independent reader steps, assurance and disclosure limits, request syntax, equations, benchmark commands and results.

## Execution

Freeze the registration and an integer control first. Connect the proof and run rejection tests. Accelerate the expensive author stages. Check a transferred packet and record end-to-end results before optimizing the next limiting stage.

## References

[Objective](../research/intents/I0001-goal.md), [connected claim](../research/intents/I0559-connected-claim.md), [shipping question](../research/intents/I0585-shipping.md), [policy replay](../research/observations/O0261-connected-claim.md), [native reader](../research/observations/O0266-vocabulary-proof.md), [CUDA readout](../research/observations/O0269-split-opening.md).

# Compile a device-resident author for Qwen3-0.6B

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-17 |
| Status | proposed |
| PR | |
| Depends on | [Connected claim](qwen3-inference-proof.md) |
| Supersedes | — |

## Summary

Prepare a static CUDA dataflow from the inference and verification relations. One submission on a prepared H100 consumes a fresh prompt and response, then returns the complete proof. Retain a separate CPU reader and the existing mixed author as controls.

## Intent

### Goal

Measure the practical cost of proving the entire supplied history on one GPU. Expose setup, hot latency and output separately. The only online host duties are transferring the endpoints, submitting the prepared computation and waiting for completion.

### Invariants

- Keep the registered once24 integer specification including the three exact corrections, the tied embedding, all causal keys and the original wide O coefficient. Check every target even after a disagreement. The reader checks the policy from authenticated outputs.
- The author never receives a trace, leader list, challenge, per-request digest, reduction or partial proof computed on the host. Device errors or exhausted bounded work invalidate the result. The model and public shape may be prepared and cached before IDs arrive. Log how much preparation is tied to each shape.
- Do not read any intermediate result or run callbacks on the host. The GPU must finish framing, checks and serialization before the host learns the result length. The verifier derives the public setup, schedule, statement and challenges independently of a potentially malicious author.
- Preserve the pinned Akita verifier including transcript work. Retain separate domains for incompatible transcripts. Disclose advice and any extra interactive loss. Make no hiding, production security or fair sampling claim.

### Non-goals

The initial profile need not cover every token count or model. Proving autoregressive generation on the critical path, training, hiding public intermediate data and proving checkpoint quantization inside the request are out of scope.

## Evaluation

### Acceptance criteria

- Check a full 1024-source, 1001-target history against an independent implementation. Verify a second fresh input on a reused graph. Check complete evaluation and strict generation separately. Report any shape, integer or capacity limits.
- A reader without the checkpoint must reject a modified history, wrong registration, changed opening, omitted bytes and trailing data. Test failures followed by a good replay for stale state.
- Attribute latency and memory to online work and preparation separately. Include input, output, device workspace, any intermediate host transfers and synchronizations. Only report a full time after an independent reader has accepted the serialized packet.

### Testing strategy

Compare integer boundaries and digest traces with the fixed reference. Exercise singleton PCS openings with the unmodified CPU verifier before relying on a composed graph. Inspect capture and submission, run negative tests and archive aggregate H100 receipts. Avoid retaining user prompts or large temporary packets in Git.

### Performance

Use the [paired control](../research/observations/O0285-catalog-pair.md). Measure the critical path to a device packet, the extra cost to transfer it and the warm request wall clock. Keep validation or profiling copies separate. Optimize using H100 measurements.

## Design

### Architecture

Compile a graph for a public shape. Give it an input slot, a result slot, precomputed matrix images and reusable scratch sliced by lifetimes. Run exact matrix products and small integer reductions on device. Keep short trace planes compact. Bind row disclosures and commitments before any dependent draws. Use parallel hashing and separately framed challenge streams when the original transcript would serialize large messages. Independent work may overlap after each dependency. Small rounds can continue within one block.

Test stacking signed planes as high variables to turn each vector claim at one point into one native opening. Bind all evaluations before sampling the extra coordinates. A false vector differs by a nonzero multilinear polynomial of degree at most the number of high variables, assuming binding of each committed polynomial. Include padded zero evaluations. Append native proof bytes on the device in canonical order.

The auxiliary comparison resolution may vary by target. Bind it before sampling any comparison challenge and reconstruct the integer direction independently from authenticated outputs. Exact leader scores, the model registration and inference remain unchanged. [The projection bounds](../research/Akita/ReadoutGrid.lean) permit a byte per row without widening the signed high digit. An exhausted edge or byte budget still invalidates a request.

### Alternatives considered

The existing application is a useful reader and integer oracle. Its host sequencing would force intermediate traffic. The user's CUDA opening runs complete recursive folds but its reference build changes the per-round work policy. Check singleton compatibility and restore the scheduled work. Revisit the ordered group representation if padded singletons are too large or incompatible.

## Documentation

Document the setup, supported shapes, wire domains, disclosure and error conditions, verification commands and measurement boundary beside the author.

## Execution

1. Confirm the signed layout and binding algebra. Check the exported schedule against the CPU verifier.
2. Build the independent device execution, including all public messages and failure paths. Keep the reader independent of CUDA.
3. Exercise safe replay and full proof checks on one H100. Record the results, limitations and next bottleneck.

## References

- [Research question](../research/intents/I0587-device-author.md)
- [GPU transcript controls](../research/observations/O0055-device-level.md)
- [Prior grouped CUDA application](../cuda/qwen/README.md)
- The sibling akita-cuda checkout at 5c9cb00 supplies the original CUDA opening. The [pinned Rust dependency](../qwen3-proof/build.sh) defines reader behavior.

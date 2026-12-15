# One authenticated opening of the full synthetic weight root

| Field | Value |
|---|---|
| Author | @ClankPan |
| Created | 2026-12-15 |
| Status | proposed |
| PR | — |
| Depends on | [Single root](akita-single-root.md) |
| Supersedes | — |

## Summary

[The dense trial](../research/observations/O0084-dense-rounds.md) leaves the clients trusting 373 polynomial values. [I0233](../research/intents/I0233-model-opening.md) asks whether they can check those values against one fixed commitment with the existing Akita verifier and what that costs.

## Intent

### Goal

Measure a reusable registration and a complete opening of the same synthetic source as the dense trial. The configuration is provisional.

### Invariants

- Use the pinned W13 schedule, physical point, signed generator and padding of the dense trial. Check all extents before dispatch. Require a single backend owner and reject any fallback that would materialize the full model.
- Use the [proved digit split and interval](../research/Akita/ModelOpening.lean). Test both A rows with independent signed negacyclic arithmetic. Reconstruct the inner images from the two modular products. Leave ordering, outer commitment and all subsequent checks under Akita's ordinary protocol.
- Derive the diagnostic point and challenges using the registered commitment. Bind each verifier's expected slot to its own local equations, the ordered vector of message digests and the authenticated terminal values. Pin the registration outside the proof. A changed statement or proof must fail. A shared public synthetic workload supplies the inputs.
- Return partials only for the actual point in the requested order. Read the sparse Fold challenge from the upstream callback, including any retry. Require canonical public values and consume every byte. Keep the upstream setup check and recursive verification.
- Isolate bench code and public data from the production trace, importer, arithmetic and golden files. No new production soundness claim follows.

### Non-goals

This measurement excludes real quantized weights, embedding, request-specific trace authentication, inference, end-to-end security and privacy. It does not assert parity with FlashProve.

## Evaluation

### Acceptance criteria

- [x] Verify representative coefficients of the two full A rows directly. Record all image sizes and the fixed commitment.
- [x] Register all 373 polynomials and use a genuine Akita transcript to open them together. Count all response passes and specify the timed boundaries.
- [x] Verify from public files in an independent process. Reproduce the local claim checks for every slot and reject mutations to the session, point, claims, commitment and proof. Retain a replayable public sample and tested instructions.
- [x] Separate setup, preprocessing, online arithmetic, recursive proof and verification as far as the public API permits. Preserve process and GPU memory measurements and state any unmeasured overlap.

### Testing strategy

Check the [Lean statements](../research/Akita/ModelOpening.lean) and local index and arithmetic controls. Use Akita at b2a2506e0f3b4f86321106d253c4a8521c434e99 with a fresh verifier. Check the graph after registering observations. Apply repository workspace checks at final integration. No ONNX behavior changes.

### Performance

Use the approved single Secure H100 resource and job limit of the earlier benchmark. Report root registration separately from per-batch cost and compare only compatible stages. Include host buffers and transfer time for the inner images, partials and challenge response.

## Design

### Architecture

Use a disposable Rust driver in bench/akita-opening-chain/research/model-opening. Import one external-only source per polynomial. Its shared operation supplies the inner images to CpuBackend. The group opening callbacks provide packed partials and sparse responses. A separate Python device worker executes the two modular transforms and the existing full dense reduction. The verifier requires the catalog, pinned public registration and public statement and proof.

### Alternatives considered

Full CPU materialization of the signed source would take 801 GB. A smaller or repeated polynomial can test the API but misses the group width, real response aggregation or image cost. The two-modulus reconstruction trades extra limb products for fewer source transforms. A single authenticated measurement will determine how much work to spend on it.

## Documentation

Keep the numeric conditions, sampling checks, public replay instructions and timing boundaries in the bench directory. The graph distinguishes verified identities and measured trials.

## Execution

Check the CRT bounds and call order first. Build and run the whole registration and proof with a public reference on one device. Verify the recovered files locally. Reassess which of the remaining costs matters for I0001.

## References

- [Akita custom source](https://github.com/LayerZero-Labs/akita/tree/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-cpu-backend/src)
- [Akita Fold](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/akita-fold.md)
- [Earlier packed inner operation](../research/intents/I0135-inner.md)

# Maverick linear products against a compressed model registration

| Field | Value |
|---|---|
| Author | @ClankPan |
| Created | 2026-12-15 |
| Status | proposed |
| PR | — |
| Depends on | [Model opening](akita-model-opening.md), [single root](akita-single-root.md) |
| Supersedes | — |

## Summary

The [registered synthetic source](../research/observations/O0085-model-opening.md) leaves out compressed data transfer, integer conversion and real local work. [I0234](../research/intents/I0234-compressed-registration.md) and [I0235](../research/intents/I0235-integer-products.md) test them on the first held-out Maverick batch. The implementation will report what remains unauthenticated.

## Intent

### Goal

Register the exact 433 non-embedding tensors and check one authenticated model opening against the projected raw integer products of each of the 24 requests. These choices are experimental.

### Invariants

- Use the published five-shard hashes and the canonical checksum of all 434 tensors. Check dimensions, quantization, one exponent per tensor and zero padding. Include the embedding in the conversion check and inference only.
- Record the registration pin independently of the online proof. Bind the weight checksum, layout, policy, KL, catalog and public commitment to that pin. Include the ordered request hashes in the public input to the reduction.
- Use the pinned integer interpreter with all range checks. Record raw products before shifts, rotary mixing and clamping. Preserve original causal and expert row order. Give the two contributions to one down sum identical destination tags. Check routes and 24 next tokens against the archived replay.
- Check the per-slot claim against a second computation from the full model vectors. Check the terminal local reads by a direct independent contraction. Use an ordinary setup-checked Akita proof for the model. The verifier must reject changes to the model arguments and the supplied boundaries it uses.
- Keep public results, disposable build work and raw weights separate. Keep source shards and raw activations off the repository. Use an ordinary worker account. No change to production traces, ONNX, FlashProve or the Akita checkout.

### Non-goals

This test takes the output projection and input terminal evaluations as trusted local statements. The trace, embedding, nonlinear checks, model registration provenance and agreement with arbitrary inputs remain outside the proof. No privacy, full security or performance parity claim follows.

## Evaluation

### Acceptance criteria

- [ ] Reproduce the complete integer tensor checksum and all five raw hashes, including tests of the slab order at short final pieces.
- [ ] Register the full non-embedding source using real data. Open the model using actual CPU prover challenges. Test an independently checked statement and altered inputs.
- [ ] Reproduce the archived routes and all predictions with measured projection work. Compare all 24 projected output claims and 1,248 local terminal reads independently. Test a slot without peer rows.
- [ ] Measure compressed bytes, transfer passes, preparation, registration, inference, projection, proof and verification within their actual boundaries. Preserve host and device measurements with the scheduler limits and accounting scope.

### Testing strategy

Check discrete addresses and algebra before device execution. Exercise all storage types against the reference conversion. Include endpoint and tag checks. The [earlier replay](../research/observations/O0082-maverick-routes.md) and [previous proof](../research/observations/O0085-model-opening.md) supply independent controls. Verify recovered packet data locally. Keep workspace tests for final integration.

### Performance

Keep the established single Secure H100 limit and active deletion watchdog. Avoid holding a second copy of the full compressed data. Do not add separate memory peaks as if they occurred together. Compare with the existing native and Ω measurements only within their stated limits.

## Design

### Architecture

Use an isolated benchmark under bench/akita-opening-chain/research/maverick-products. Read public GGUF ranges into temporary host memory. Reorder compressed blocks per tensor after checking the original bytes. One decoder serves natural tensors and W13 slabs. Instrument the Python product calls and use the active CUDA stream. Accumulate separate claims and local inputs. Release inference work before the final dense buffers. Retain the same Akita kernels and public verifier.

### Alternatives considered

The synthetic path lacks real weights and routes. Excluding unused experts would change the model opening for little expected benefit on this batch. An uncompressed reload exceeds the host limit. The layer-wise conversion needs careful profiling and may need a separate representation for verification.

## Documentation

Document the measured work and unverified assumptions beside reproducible public data. Link the observations to the research graph.

## Execution

Check the compressed layout and product identities. Build a single public worker. Require hashes, replay and equation controls before interpreting online times. Check the returned proof from a separate verifier and price the remaining trace work.

## References

- [FlashProve integer inference](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md)
- [Pinned block decoder](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/integrations/vllm/integer_model/integer_model/block_weights.py)
- [Projected product geometry](../research/intents/I0227-model-inputs.md)

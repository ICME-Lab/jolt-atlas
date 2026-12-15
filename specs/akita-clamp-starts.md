# Shared lookup for query, key and value starts

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-15 |
| Status | proposed |
| PR | — |
| Depends on | [Gate intervals](akita-gate-intervals.md) |
| Supersedes | — |

## Summary

Use the two existing argument trees, a smaller central SiLU interval and tagged quotient starts to bind all three inputs to the reference attention function.

## Intent

### Goal

Verify the full signed clamp domain and aligned remainders for each Q, K and V piece. Account for rotary and nonrotary cases. Make the clamped values available for future attention equations at the normal trace point.

### Invariants

- Keep the fixed public workload, pinned table digests, one Akita opening per committed trace and the earlier public client inputs. Give any new registration a distinct receipt.
- Bind the role, both shared copies of the width bit and all signed values before drawing tag coefficients. Use both product poles and the corrected last-pair weights.
- Validate the complete new SiLU partition and every legal clamp representation. Bound all lifted integer differences explicitly. Maintain the earlier count, router, state, embedding and decision tests.

### Non-Goals

This experiment does not prove attention outputs, internal norms, privacy or a global security target. Production APIs remain unchanged.

## Evaluation

### Acceptance Criteria

- [ ] Verify both representations and the conditional modular lift in Lean. Enumerate the full domain and test the emitted device indices, including endpoints and the new plateaus.
- [ ] Check two queued registrations and altered proofs. Test non-Boolean points, altered tags, swapped residual domains, mismatched widths, all last pairs and changes to the new trace reads.
- [ ] Compare the signed and clipped values against the reference on 24 requests at all 48 layers. Use two independent isolated recipients and a full CPU audit.
- [ ] Report signed geometry, client bytes, opening checks, GPU and host peaks, setup, online work and changes relative to the earlier fixed workload.

### Testing Strategy

Check sampled products and full-domain identities independently of the CUDA implementation. Compare all reference inputs during inference, then verify compressed claims without the live arrays. Include repository checks.

### Performance

Retain the two current occurrence trees and one trace opening per layer. Adjust peak scratch allocation and report any exposed waits.

## Design

### Architecture

Use the [two-key decomposition](../research/intents/I0262-clamp-starts.md) with A, j, c and R in signed planes. Provisionally reserve 194 planes per slot and 291 polynomials. Use the 14 previously inactive roles for seven starts and seven residuals. Check linear reconstructions in the same terminal as all other projections.

### Alternatives Considered

A direct clamp table for the quotient still needs the remainder range check. A single 27-bit table grows beyond the existing count space. A width tag lets us use short contiguous residue intervals for both.

## Documentation

Record assumptions, the public table and layout, role order, reproduction commands and costs. Describe the gaps before a complete inference proof.

## Execution

Check arithmetic and the layout. Test device indexing, the catalog and product reductions. Run the volume-backed replay and audit. Record costs and outstanding questions.

## References

- [FlashProve attention](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md#6-attention)
- [Aligned low words](../research/intents/I0244-aligned-shift.md)
- [Gate intervals](../research/intents/I0261-gate-intervals.md)

# Measuring the cost of moving CUDA row advice into the proof

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-18 |
| Status | proposed |
| PR | |
| Depends on | [Device author](qwen3-device-author.md) |
| Supersedes | — |

Status is `proposed` until the implementation merges, then `implemented`. A spec is frozen at
merge. It records what was decided and why at that point in time. The code is the source of
truth for current behavior, and nobody updates old specs when the code moves on.

## Summary

Measure how many bytes of the registered Qwen3-0.6B inference proof can be removed at what cost in CUDA proving and independent verification. Keep the existing application as a control and make experimental variants reproducible outside the production checkout.

## Intent

### Goal

Compare the same supplied prompt and response under the same pinned once24 registration. Separate public transport compression, fewer disclosed row values and cheaper verification equations. Hold the number of proof lanes fixed within each comparison.

### Invariants

- Keep the token history, target count, all model weights and corrections, fixed-point rounding, causal diagonal, policy and request binding unchanged. Reject invalid arithmetic. Preserve the three native openings. The separate Qwen executable does not use the ONNX op surface or change the atlas-trace contract.
- Bind all row data before sampling range and lookup tests. Keep integer membership and both adjacent inequalities. The prover may not select another shift or rotary divisor, omit a target, alter any gap or substitute an unauthenticated row. Preserve the constant-one terms in weighted lookup. Prove the new integer and field identities separately from the computational assumptions.
- Include every active trace plane in the root and opening. Bias live unsigned words by 32768, set unused live slots to logical zero and use zero committed signed words in padding. Mask time coefficients outside the live prefix. Check the new domains, canonical encodings, lengths and complete consumption independently. Use a separate executable for each new protocol. No automatic fallback to a weaker verifier.
- After preparation, only ID transfer, CUDA graph launches, waiting and receipt of the finished packet are online host duties. Use the maintained volume, spending ceiling and idle guard. Keep failures separate from completed runs.

### Non-goals

No change to a shipping format, cryptographic parameter promotion, zero-knowledge claim, training, ONNX implementation, separate CPU author for the experiment or prediction of latency on another machine.

## Evaluation

### Acceptance Criteria

- [x] Reproduce the baseline and expected byte deltas. Retain a separate row-only arm and a combined arm. Use all 1024 live positions and 1001 predictions, also a short non-power-of-two and a single-position control. Include a non-greedy case.
- [x] Check exact prediction reports against the trusted control. Verify each distinct complete GPU packet on the independent Rust path. Reject truncation, altered public rows or binding, crossed formats, altered application or opening data and invalid requests. Include deliberately inconsistent row or energy material inside an otherwise regenerated transcript.
- [x] Check the coefficient identities, interval boundaries, direct roots, last group padding and actual stack widths. Record what the tests establish separately from any conditional soundness estimates.
- [x] Record bytes, session count, completed hot latency including both transfers and independent reader times with conditions. Keep paired and single-session measurements separate. A measured slowdown is an admissible result.

### Testing Strategy

Use the standalone Rust workspace tests and checks for the control and affected readers. Use the CUDA worker and received packets for the actual application. Run Lean and inspect axioms for the integrated identities. Validate the exploration graph and evidence. No new ONNX ops, zoo hashes or zk feature gates are involved. Run the outer workspace checks separately.

### Performance

Use the H100 80 GB prepared author and original run-69 histories. Report warm sample counts, medians, strict verification conditions and packet transport separately. Expect 4480 fewer advice bytes per live position from attention, another 3360 with three-byte head codes. Include any trace evaluation growth. Compare the actual commitment, range, lookup and terminal costs. A label-count estimate alone cannot rank these changes.

## Design

### Architecture

Stage copies of qwen3-proof in temporary directories via a benchmark recipe. The GPU kernels in device produce the prefix, range words, lookup weights, moment share and final trace coefficients. The reader in src constructs the same checks independently. Use a fresh eight-byte domain family for each variant. Preserve the original root capacities, ordered lane binding, query order, commitment setup and network volume cache.

The row-only arm uses [centered mass](../research/Akita/CenteredMass.lean) and two packed 1024-channel planes at the end of both trace and range. Shift by 2³¹ before splitting. Append the unsigned deficit and predecessor excess in the second plane. The combined arm uses the [single rotation guard](../research/Akita/RotationGuard.lean) and the [exact occupied intervals](../research/observations/O0317-row-return.md). Publish a checked band and step index. Bind two high limbs and test the complementary virtual lows. Fold their only energy occurrence into the existing scalar for causal products. Shorten the last range tree only where its actual padded length changes. A further arm may hide additional coefficients if separate proofs and cost accounting justify it.

### Final direction extension

After the factored control, [one more arm](../research/intents/I0614-final-read.md) removes the public copy of the final hidden row. Bind one extra signed plane with the prediction suffix and expose two integer energies, replacing 2,048 bytes by 12 per prediction. Reuse the original signed H, gain and step. Apply [the two integer lifts](../research/Akita/FinalRead.lean) before interpreting the outsider comparisons. The auxiliary row may be any signed row meeting both bounds. The exact leader and exception checks, step range, inference semantics and vocabulary coverage must be identical. The current author continues to use nearest rounding.

Use the existing directional test with two more row tags, one extra short product and unchanged high dimensions. Retire the obsolete public row projection. Feed the matrix terminal for every coarse and exact edge into the shared signed trace. Include the step, two energies and signed plane root in the first seal. The protocol has its own domain. This remains a temporary device experiment.

- [x] Compare the factored and final arms on the same accelerator with the original long history, a single target, single and paired lanes, non-powers of two and ordered sampling. Include strict mismatch and invalid input checks.
- [x] Reject regenerated inconsistent coarse, norm and distance data. Reconstruct N and D independently from the reference H and registration. Check every schedule draw, opening width and protocol byte count.
- [x] Report the exact byte delta, warm timings and limitations alongside the existing controls.

### Selected QKV channels and explicit signed inputs

The [time-column measurement](../research/observations/O0323-carry-cover.md) motivates [an additional comparison](../research/intents/I0617-selected-channels.md). Keep the run 72 final arm as an exact-byte control. Its coarse signed bound was a premise of F4170. Check that premise in the next arm with a live shifted range word for C, including signed zero at every position before the suffix. Two more arms add four or eight trace and range planes for selected signed QKV high words. Use fresh device domains. The same three opening widths and padded range tree suffice. Do not apply the proposed layouts to a release.

For each projection, encode the number of residual edits in the low 21 bits and the selected count in the high 11 bits. List strictly increasing local u16 channel indices followed by the existing five-byte residuals, disjoint from those channels. The reader enforces a total cap of 4,096 or 8,192, occupancy bounds and per-plane limits. No assumption about which channels are selected is needed. Preserve all low-only range reads, full logical projections, RoPE indices, energy and value reads. Keep the map alive across both suffixes. The reader in trace.rs, ranges.rs and linear.rs must reconstruct the new coefficient using the time projection of the original channel and the point of the new channel. The author in device/ must apply that same transpose on the signed stack, including the compact coefficient permutation. Only the original physical low receives the low range contribution. Charge ranges on all new inputs. Prove the lift in the order required by the previous independent bound. Keep the common reader optimizations for all comparisons.

- [x] Reproduce the earlier full vector hash, verify the three new full histories in one- and two-lane modes and exercise a direct case, ragged time, ordered sampling, strict mismatches, selective and residual edits, and invalid requests.
- [x] Compare every decoded column against the earlier list on identical histories. Recover the two readout energy reports from the earlier H. Match every application draw and header, prefix, application and native byte count. Recheck all depth costs. Include malformed map tests, crossed domains and proof regenerations with inconsistent coarse or high material.
- [x] Report the exact tradeoff on one H100 with reverse-order warm measurements and the independent cached projective reader. Include GPU setup, return and replay memory as separate costs. Keep the limitations on soundness, memory and generalization explicit.

### Alternatives Considered

An offline [lossless control](../research/observations/O0316-public-prefix.md) preserves existing checks and disclosures. Fully private root arithmetic requires additional products. Separate the measured partial move from the prospective full move. Keep the steering effect of host speed, CPU work, transport and GPU time distinct.

## Experimental status

The [matched measurements](../research/observations/O0319-row-cost.md) cover the three cumulative controls and both lane counts. The third arm uses [axis tags](../research/Akita/FactoredRows.lean) for the jumps, mass, exact scores and directions. The [final read](../research/observations/O0320-final-read.md) compares the last two staged arms and reports the independent reader optimization separately. The [column comparison](../research/observations/O0325-selected-channels.md) covers explicit coarse membership, four and eight packed planes with matched reader optimizations and the prior full vector control. These checks apply to the staged experiment only. Release integration remains separate.

## Documentation

Keep reproduction commands, measurements and limits with the benchmark. Link conclusions to the exploration graph. The release instructions remain unchanged.

## Execution

Establish the projection and interval arguments first. Stage the two readers and GPU variants. Prepare and check the complete experiment before leasing. Verify all returned data and retain the scope of any failed comparisons.

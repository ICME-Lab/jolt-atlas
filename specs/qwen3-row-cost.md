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

### Hidden head divisors

Compare against the four-plane run 73 control using the same cached projective reader. Work only in a freshly staged copy with separate single, vector, pair and bulk hash domains. Replace all remaining Q/K codes by the [complementary factors](../research/intents/I0619-dyadic-head.md) and [seven products](../research/Akita/HeadFold.lean). Keep all existing inference and request semantics, model pin, range tree sizes, timing boundaries, opening depths and the two checks on the last readout. This trial may change neither the release packet nor the deployment policy.

In the device layout from core.cuh and the Rust trace layout replace the two interval high columns with A low and high, C low and high, L high, U high, b, r, q, v, s, z in order, all unsigned. Their range words start at 939, followed by the virtual L low, U low and w. The coarse check is word 954 and selected columns use 955 through 958. Verify every physical word at every live time. For non-head columns the three virtual reads are zero. Mask all moment reads and both factors outside the 672 live heads. Padding beyond the live time uses unsigned range zero and signed trace zero. Perform the exact integer calculations in sufficient width for both branches including the smallest root. Remove both the 24-byte-per-group-per-position code block and all its offsets in advice.cuh and trace.rs.

At the end of the range reduction retain the two time vectors and one channel vector for each rotary block. Commit the previous causal share plus the entire second line of F4217 starting at −(q+1)vW, which is the rotation share in F4218 before drawing any new moment tags. The uncontracted input, high digit and constant portion stay in the linear trace goal. Draw 116 + 7×672 + live independent elements in one call. Use the last live elements as the common time vector for all row types and keep their row labels distinct. Charge the input energy to Y with coefficient −128λ₀. Append seven moment pairs at indices 198 through 204 using the same moment reduction. Test the constants against the independent Rust reader. Use 410 terminal elements and 470 trace planes with 940 terminal elements. Route the rotary contributions through the original RoPE phases and high digits before selecting QKV channels. Include both projection implementations and both moment schedules. Preserve the three existing openings. Include the sampling cost, memory lifetimes and offsets explicitly in the comparison.

- [x] Verify the observed identities and all occupied interval endpoints on both branches, with synthetic signed numerator controls. Include both extremal dyadic factors, virtual words, alias checks and the per-channel transpose. Establish the conditional algebra in Lean and inspect the term dependencies.
- [x] Reproduce all common four-plane digests. Check the new one- and two-lane reports, ragged live masks, short routes, ordered top twenty, alternate projection and compact layouts, invalid requests, cross-domain inputs and independently regenerated disagreements in the hidden words. Retain explicit failures. Reject strict mismatches separately from valid evaluation.
- [x] Account for every shared prefix, native suffix and application difference and check the observed Fiat–Shamir schedules against a depth sweep. The expected vector application increase is 544 bytes and the prefix saving is 2,016 bytes per source position. Report matched H100 wall time, startup, reader time, communication, reservations, return cost and unresolved soundness assumptions. A slowdown is an admissible finding.

### Alternatives Considered

An offline [lossless control](../research/observations/O0316-public-prefix.md) preserves existing checks and disclosures. Fully private root arithmetic requires additional products. Separate the measured partial move from the prospective full move. Keep the steering effect of host speed, CPU work, transport and GPU time distinct.

## Experimental status

The [matched measurements](../research/observations/O0319-row-cost.md) cover the three cumulative controls and both lane counts. The third arm uses [axis tags](../research/Akita/FactoredRows.lean) for the jumps, mass, exact scores and directions. The [final read](../research/observations/O0320-final-read.md) compares the last two staged arms and reports the independent reader optimization separately. The [column comparison](../research/observations/O0325-selected-channels.md) covers explicit coarse membership, four and eight packed planes with matched reader optimizations and the prior full vector control. The [hidden head comparison](../research/observations/O0326-hidden-heads.md) covers both schedules, full-width return and the independent seven-product reader. These checks apply to the staged experiment only. Release integration remains separate.

### Residual directions inside the unused head channels

Compare the hidden run 74 control with the [14-word direction certificate](../research/intents/I0620-direction-slack.md) on the same histories. Keep the registration, ladder, numerator checks, rounding tie rule, sparse predecessor witness, policy and targets. Retain the upper digits on wide rows. Use separate domains for all four packet types. Keep the experimental code in a cumulative patch after hidden and keep release behavior unchanged.

Store Q, V, W in physical head words 0–9 at 672+s and J in 0–3 at 736+s for stage s. All 14 digits are unsigned, including the high digit at weight 2⁴⁴. At 672+s use Q, V, W and J in the first four head products, including the J read from 736+s. Mask the remaining products and time padding. Transpose the left factors onto the original columns, including the stage- and time-dependent radix for Q. Preserve all virtual-word masks. Check all physical limbs in live time. Keep the earlier moment count, signed offset, causal share and range groups. Retain the original row and head axes. Append two independently tagged residual equations per stage before the single shared live time vector. Mask them using the public predecessor and gain. Check their constant terms and known right terminals with the same time factors.

Encode an ordinary row in three little-endian bytes, with the low word equal to stride minus one and bits 16–20 holding the band. Require a zero low word at band zero. Use bit 21 for the extra count byte on a nonempty jump. Reject reserved bits, unregistered points, nonpositive or oversized improvement, base jumps, bad indices and duplicate support. Keep the original jump values and sparse improvement check. The third byte must be completely separate from the following data.

- [x] Prove the integer lift and its honest converse, independent row identities, storage layout and terminal transpose. Check all old direction records and synthetic base, wide and band-boundary cases using exact integers. Include the nonempty correction branch and the maximum representable divisor.
- [x] Reproduce all common hidden digests. Verify ordinary and paired strict reports, mismatches, ordered sampling, ragged and short histories, upper digits, every schedule, inconsistent words, malformed codes, crossed domains and invalid input. Check every retained public row and earlier readout and selected-channel value. Preserve failures.
- [x] Account for 18 bytes saved per direction minus one count byte per nonempty jump. Expect unchanged application length, 114 extra elements, the same 205 product pairs, 470 trace and 959 range planes, and variable native sizes. Measure both orders on an H100 and with the independent reader, separating setup, memory, communication, offline transport and conditional depth accounting.

The [direction measurements](../research/observations/O0327-direction-slack.md) include the two nonempty jump controls on the full-length vector. This comparison keeps the same padded sizes.

## Pricing vocabulary rows and encoding the sorted Gate tail

Compare three cumulative device authors after [the direction trial](../research/observations/O0327-direction-slack.md). Keep the existing `slack` proof as the matched control. `price` changes only the GPU's projection step choice. For nonnegative gap g, use the two thresholds in [GapTails](../research/Akita/GapTails.lean) with e=10. Accumulate −5 at the positive threshold and +13 at the negative one when strictly between 0 and 256. For denominator zero omit the update. Use 10 times the row radius for the displacement estimate. Reject a norm floor k above 256. Choose the smallest minimizing step in [k,256], using bin j for the transition from j to j+1. Keep the existing signed scores, caps, exact checks and rejection behavior. Each signed high costs five bytes. A negative edit outside the leader set costs another eight. The fixed-step path remains fixed. Unrepresentable honest traces may still fail. No relaxation of the reader and no CPU selection.

The `gaps` arm uses fresh family j domains and the same price choice. Replace only the sorted signed tail in the GPU prefix by the [32-lane code](../research/intents/I0622-gate-gaps.md). Retain the entry count bounded by min(2²¹,live·84·1024) and all other shape limits. Hash the new bytes directly. Check each width before reading its ballots and require a nonzero top plane whenever present, zero unused lanes and a bounded widened cumulative rank. Keep the dense core, lookup cells, model, policy, point sampling and independent readers unchanged.

- [ ] Reconstruct the original signed tail for every archived case. Compare group widths and larger dense cores separately. Prove the rank and bit-transpose identities in Lean.
- [ ] Match the predicted step, signed edit counts and literal leaders for covered requests. Compare the encoded bytes with a separate reference. Require equal decoded vocabulary and gate values between the two priced arms. Replay new packets, old controls, both challenge counts, invalid requests, regenerated disagreements and malformed lists including nonminimal widths and rank overflow. Require decoder-specific diagnostics. Cross-read the two family i formats.
- [ ] Account for every prefix byte and all native and application sections. Report matched H100 timing, independent reader time, staging, reservation, return and conditional application counts separately. Include a short length, a ragged request and ordered top twenty. No throughput or size improvement is assumed.

## Documentation

Keep reproduction commands, measurements and limits with the benchmark. Link conclusions to the exploration graph. The release instructions remain unchanged.

## Execution

Establish the projection and interval arguments first. Stage the two readers and GPU variants. Prepare and check the complete experiment before leasing. Verify all returned data and retain the scope of any failed comparisons.

# Akita proof of complete hidden normalization

| Field | Value |
|---|---|
| Author(s) | @ClankPan |
| Created | 2026-12-17 |
| Status | proposed |
| PR | |
| Depends on | [Qwen fold](akita-qwen-fold.md), [common mass](akita-common-mass.md) |
| Supersedes | — |

## Summary

Can one projected test on all hidden states replace explicit signed intervals for every input and normalized output? Measure an exact arithmetic control and then spend a separately measured change in prediction quality to remove another occurrence per location. Include all 57 hidden and final normalizations at all input positions.

## Intent

### Goal

Compare independently read native Akita proofs on matched [historical inputs](../research/observations/O0227-centered-lanes.md). The first pair has identical integer inputs and outputs. Hold the inputs fixed for a third arm using [adaptive arithmetic](../research/intents/I0513-bounded-scale.md). Assess propagated quality separately over complete fixed histories.

### Invariants

- The statement fixes the rule, real length, gain rows, packing including the scatter bitmap, and expected signed commitment. Recheck every integer public parameter and derive all row coefficients. Use a single group for the private inputs, outputs, optional quotient auxiliaries and packed high corrections. No trusted copy of the private source in the reader.
- Use exactly one physical permutation per stage. Cover every real coordinate once. Enforce zero energy on shifted padding. Lift every energy from the field before using it for an integer bound. Require an exact quotient with the declared rule on the recomposed values. No branch on an unproved canonical split.
- Bind all side information, including energies, histograms, offsets, parity and commitments, before binary supports and membership poles. Bind bounded responses before their projection. Use fresh independent randomizers when combining constraints. Authenticate the scatter at the final polynomial read. Verify both poles, strict framing and the complete opening with statement binding.
- Never omit a failed support or a token. On honest overflow record the attempt and fall back to direct low and high interval checks for the same integer rule and source. Test both direct paths. No retry with new support.
- Keep this experiment outside production. Preserve the [trace interface](../crates/atlas-trace/src/lib.rs), all ONNX operators, proof formats and existing checks.

### Non-goals

No claim about adjacent updates, generation, privacy of the disclosed side data, checkpoint authentication, the computational security of a production instantiation, or whole-model speed. The committed rows may be unrelated between stages. Public gains and the external commitment are statement inputs. The verifier does not establish how they were obtained.

## Evaluation

### Acceptance criteria

- [x] Check complete time geometries including the first position, support sizes and honest failure estimates. Prove the algebra used to transport time weights and authenticate the high scatter. State the probabilistic and integer assumptions.
- [x] Compute conditional quality at all fixed targets and report the cost of variable divisors, with matched controls, uncertainty and coverage.
- [x] Prove and independently read all three arms, including a non-dyadic case with all 57 stages and a full 1024-position case. Check original and adaptive values against an independent integer calculation. Match the original commitment between direct and projected proofs.
- [x] Test off-grid contraction, signed boundary cases, all padding, malformed transcripts, altered statement, side data, commitment, reductions and opening, and fresh inconsistent arithmetic. Check a forced fallback. Preserve commands and compact results.
- [x] Rotate matched runs on the same machine. Include warm setup policy, author and reader times, phase costs, peak memory, source counts, proof and side bytes. Count failed attempts. Report losses too.

### Testing strategy

Use the graph and Lean checks for the identities. Use Python and the isolated Rust dev tests for integer, layout and terminal checks. Run release benchmarks and replay proofs in separate processes. Include explicit negative tests outside the workspace. Follow the workspace format, Clippy and nextest checks in AGENTS.md for integration.

### Performance

Compare within each shape and arithmetic boundary. Separate setup and trace extraction from constructing the witness, committing, support generation, membership, projection, opening and verification. Retain direct controls, including the cost of testing high words. Report whether the time improvement survives the new response and transpose costs.

## Design

### Architecture

Implement the isolated driver under bench/akita-opening-chain/research/centered-normalization. Use the [existing two-pole product descent](../bench/akita-opening-chain/research/common-proof/ranges.rs) with one public count histogram per tree. At a Boolean site verify the original 24-bit remainder using two 16-bit labels or an adaptive shifted remainder using one label. Direct range checks add two signed low labels and a separate small high tree. Projected checks use [centered responses](../research/intents/I0516-centered-lanes.md) on the complete recomposed X and Y. Choose a 256-position cap on the low time lanes and XOR the time with the stage.

Mix energy and membership, then join the prebound projections after the low time rounds. Sumcheck time before channels so the public coefficient times the square has degree three only in time. Evaluate the public factorization at the mixed point, rebase the sparse high scatter by a linear inner-product check, then use the [signed group interface](../bench/akita-opening-chain/research/qwen-fold/residual.rs) with one common opening. Keep input geometry and registered parameters bound throughout.

### Alternatives considered

Removing the initial run requires another authenticated path. Stage-dependent permutations redistribute its energy while preserving complete time vectors. A separate proof for every large coordinate duplicates the terminal. Direct verification of all projected coefficients on a dense table can conceal substantial reader work. Use row and channel contractions instead.

## Documentation

Keep the transcript order, exposed data, remaining proof obligations, local reproduction commands and result links with the research. Keep private tensors, proof buffers and working builds out of Git.

## Execution

Establish integer and projection identities. Freeze geometry and the comparison. Check independent controls. Implement the isolated writer and reader, run the checks and rotate matched trials. Use the observed phase costs and quality to reassess which old questions merit reopening.

## References

[Goal](../research/intents/I0001-goal.md), [energy lift](../research/intents/I0505-energy-guard.md), [channel join](../research/intents/I0507-channel-join.md), [quotient recovery](../research/intents/I0508-guarded-update.md), [adaptive divisor](../research/intents/I0509-reverse-scale.md).

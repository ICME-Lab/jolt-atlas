# One Akita opening for three signed 4B tables

Scope is the signed model, trace and lookup argument in [the 4B proof](qwen3-4b-proof.md). The CPU reader is independent of the CUDA author. The plan follows [I0733](../research/intents/I0733-three-claims.md).

## Invariants and wire

- Keep the 4B inference rule, public request, response and stop predicate, trace, row cuts, histogram commitments and the integer registration. Keep each commitment in its original place in Fiat–Shamir.
- Version the ordinary, second and paired domains together. After the ten high coordinates, draw two extension elements once. The canonical four limbs in little-endian order form the common 32-byte binding. A length-prefixed frame contains one native proof per lane. Reject surplus bytes and prior domains.
- Use three signed one-polynomial claims of 26, 30 and 32 variables in that order with the pinned schedule. Validate its three producer profiles against the single schedules. The CPU reconstructs the ordered statement and the setup. No schedule, profile, commitment for the registered model, verifier key or matrix comes from the proof.
- The GPU absorbs the three commitment digests in native order and binds the three separate points and values. Only the first fold consumes three independent sources. Each later fold keeps its own incoming witness and setup-prefix semantics. Reuse the model matrix only after byte comparison. Implement the reduction validated in O0385 in the device build.
- Replay takes one token upload, fixed device launches, mapped output and one final wait. No host Fiat–Shamir, reduction, query calculation, correction or packet construction.

## Evidence

Check same-protocol replay determinism, strict and reporting modes, both lanes, greedy and sampled requests, response and boundary errors. Isolate native claim, session and frame changes. Measure actual communication, complete GPU replay, memory and verifier phases separately from registration. Record planner estimates separately from measurements. Keep empirical controls distinct from cryptographic security claims.

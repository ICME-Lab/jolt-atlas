---
id: I0599
from: [I0001, I0009, I0107, I0179, I0195, I0202, I0206, I0207, I0218, I0222, I0559, I0565, I0580, I0587, F1035, F1244, F1392, F1401, F1418, F1530, F3913, O0071, O0073, O0297, O0303, E04242, E04243, E04245]
keywords: [Qwen3-0.6B, composition, soundness, accepted statement, knowledge error, Fiat-Shamir, query budget, Akita, integer lift, false claim]
---

# What guarantee applies to a complete accepted device proof?

Use the [prepared H100 baseline](../observations/O0303-trace-forms.md) at about 1522 predictions per second. The engineering objective is at least 100 bits of [SNARK work-factor security](I0607-work-factor.md), preferably 120 or more, at the highest practical speed. For example, the linear 120-bit comparison at 2⁶⁴ work units requires failure probability at most 2⁻⁵⁶. See the [reassessment](../observations/O0312-work-factor.md) for a sufficient conditional bound across all positive work budgets. A target, a conditional bound and a proved end-to-end claim are three different results.

## Statement

Fix the public device registration by its trusted pin, including the model, lookup tables, conversion bounds, setup and policy code. The expected request fixes both ID lists, public tape and limit. For [the strict reader](../../qwen3-proof/src/main.rs) the unwanted event is acceptance of any response other than the prescribed once24 decisions with the stated stopping boundary. The check must succeed as a whole. The evaluation interface only asserts the reported decisions and comparison. Include every supported length and both allowed vocabulary encodings. Treat the BF16 conversion and the registration process separately from an opening under a fixed trusted pin.

## Proof obligations

1. Connect the [integer chain](I0559-connected-claim.md) and every semantic guard to this reader. Identify which values come from the public packet, which are committed and which are derived. The honest CUDA bit width does not constrain a malicious prover.
2. Under candidate polynomials fixed at the appropriate commitments and ideal independent draws, track a surviving false equality across the complete application. Include every root, suffix, affine merge, high coordinate and endpoint. Reconcile the formulas against the actual reader on complete packets. Recheck the [older path argument](I0206-cut-path.md) at each branch. A late table may depend on the earlier draws.
3. Relate ideal moves to the actual [application transcript](../../qwen3-proof/src/device.rs), including the lead digest, bulk expansion, repeated squeezes and independent native session bindings. Specify adversary queries, verifier completion, domain separation and hash assumptions. A conditional two-point bound needs both points fixed to the same earlier object.
4. Check whether the [pinned Akita assumptions](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/intro.md) supply those candidates with the required provenance. Separate local schedule pricing, the error of extraction across the whole tree, limits on oracle calls, and binding under the relevant time and memory budgets. Compare with [Akita §§10.3–10.4](https://opencryptology.org/2026/1983/text). Keep the classical random-oracle and lattice cost assumptions explicit.
5. State which rates survive summing all applicable losses for one request, and what changes when requests or attempts repeat. Candidate changes must preserve the inference claim. Measure any change in the speed tradeoff on the GPU with the same full histories.

The absence of an applicable bound is an open proof obligation. It establishes neither the advertised target nor the actual probability of an erroneous acceptance.

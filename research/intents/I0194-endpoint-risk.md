---
id: I0194
from: [I0001, I0081, I0130, I0152, I0154, I0175, I0179, I0186, I0187, I0192, I0193, F0178, F0534, F0609, F0721, F0722, F0733, F0734, F0735, F0737, F0738, F0931, F0976, F1035, F1146, F1160, F1217]
keywords: [GKR, weighted sumcheck, retained endpoints, adaptive discrepancy, product tree, LogUp, conditional soundness]
---

# Which child folds actually discard information?

Start with [the transition accounting used by FlashProve](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/lean/SOUNDNESS-PROOF-MAP.md), [the GKR reduction](https://people.cs.georgetown.edu/jthaler/GKRNote.pdf) and [our comparison bound](I0179-comparison-risk.md). A GKR level sends two child evaluations and forms a scalar at u. If only that scalar is used later, an incorrect pair can pass at one u. Here [the weighted first round](../../bench/akita-opening-chain/research/attention/endpoints.inc) checks consistency with the previous pair, reconstructs its difference and reads a single curvature. Thus both child values still affect the next test, including when the scalar coincides with the true value by accident.

## Follow the error

Fix the preceding transcript and the actual layer table. Subtract the true degree-two polynomial of [F0734 and F0735](../Akita/WeightedRound.lean). In the first round the discrepancy equals a + t(b−a) + t(t−1)k, where a and b are endpoint errors. This polynomial no longer contains u. The curvature k can depend on u. A discrepancy in either endpoint makes this polynomial nonzero. At later rounds a false weighted claim suffices. Model later messages as arbitrary functions of the preceding draws. For a fraction level, keep both numerator and denominator coordinates and project only after the preceding pair is fixed. Derive a bound for the full level including all adaptive messages. Identify the hypotheses needed to apply it to consecutive levels.

## Boundaries

Keep an affine cost at a terminal that really retains only one read. Examine [the scalar cut](I0186-cut-forest.md) and [the fraction cut](I0187-cut-fractions.md). The last upper level is authenticated through an equality on both sides. Check the same condition at every local restart. Preserve all transcript bindings in the live protocol. A conditional bound here leaves the leaf reductions, other error events, Fiat–Shamir, Akita and the integer relation open.

## Conditional result

[F1220–F1232](../Akita/EndpointRisk.lean) handle an arbitrary adaptive discrepancy tree, including the explicit wrong pair (u, u−1) for which the interpolated error is zero. The actual verifier uses the common suffix identities of [I0154](I0154-weighted-rounds.md). Once the previous pair is fixed the next first-round polynomial is nonzero even on that cancellation. The fresh scalar or fraction updates after the first coordinate may depend on everything earlier. The total is 2d units for d positive scalar rounds, 1+2d units for the fraction case. One unit is 1/q with q the field size. Conditioning on the old child draw is free in this calculation. [The audit](../../bench/akita-opening-chain/results/endpoint-risk/axioms.log) checks the accepted axioms. The live schedule keeps the child draws, including the fresh ones after the cuts.

A curve that was free to change a transmitted endpoint, a fresh fraction projection chosen before fixing its input, or a different order of variables could violate this argument. At a true terminal a single interpolation still loses the pair. [I0195](I0195-tree-ledger.md) examines the accompanying child equations and the executed schedule.

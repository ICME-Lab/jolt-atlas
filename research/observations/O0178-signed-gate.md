---
id: O0178
from: [I0001, I0443, I0444, I0457, I0458, F0333, F3026, F3027, F3130, F3132, F3133, F3134, F3135, F3136, F3137, F3138, F3139, F3140, F3141, F3142, O0169, O0177, E03240, E03241, E03242, E03243, E03245, E03246, E03247, E03248]
keywords: [Qwen3-0.6B, local counterexample, saturating activation, signed certificate, integer lift, Frobenius bound, asymmetric interval]
---

# An uncapped gate can cross the old quotient range and still lift exactly

Use the [O0177](O0177-ffn-gram.md) v16 matrices for layer 27 output 35. Extend the signed SiLU table by zero on the negative tail and the rounded address on the positive tail. Keep the Q10 label and 2³² final divisor. Test arbitrary legal input rows to this FFN. This is a static question about integer semantics.

## Local counterexample

[One Q10 residual](../../bench/akita-opening-chain/results/signed-gate/residual.txt) has squared length 274877722756. The original normalization gives denominator 1048576, reciprocal 256 and maximum stored input magnitude 10757. The largest Gate address is 162772359. Without the cap the exact numerator is −8481173524213597735, with absolute product sum 8533887445908943573. Its nearest quotient is −1974677091, outside [−2³⁰,2³⁰]. With the old positive cap, 66 labels change and the numerator is −701749347034967620. A [smaller example](../../bench/akita-opening-chain/results/signed-gate/search.csv) whose largest residual magnitude is 2689 also exceeds the old limit.

These vectors were constructed by numerical search and checked with integer arithmetic. The calculation gives no evidence that the full model reaches them on a particular prompt.

## Signed certificate

Use [I0458](../intents/I0458-signed-gate.md) at k=65536 and U₁=40632387132567 from the Up Gram bound. For each sign, select [integer multipliers](../../bench/akita-opening-chain/results/signed-gate/coefficients.csv) after 16 damped balancing steps, independently of the example input. Direct accumulation of each matrix entry in signed 128-bit arithmetic reproduced the [squared norms](../../bench/akita-opening-chain/results/signed-gate/signed.csv) obtained from split integer products. Use arbitrary precision for the sum of squares.

| Sign of tested output | Upper bound on that sign | Implied endpoint of nearest quotient |
|---|---:|---:|
| Negative | 10157667644275083161 | −2365016296 |
| Positive | 6228066523695970725 | 1450084737 |

The true bounds match the hypotheses of F3139–F3140. With the public bias +2²⁸ and a signed 32-bit quotient, the two [opposite-end gaps](../../bench/akita-opening-chain/results/signed-gate/validate.log) are 16604360067305077157 and 18228118174375528344. The larger leaves 218625899334023213 below 2⁶⁴−59. The same interval covers all remaining outputs by O0177.

The [check](../../bench/akita-opening-chain/research/signed-gate/README.md) closes a local completeness gap using the sign of the actual weights. The true numerator estimates permit values outside int64. Accumulate safely and handle the unshifted quotient in later operations. The certificate does not evaluate output quality, prove the normalization itself, bind model registration or measure proving speed.

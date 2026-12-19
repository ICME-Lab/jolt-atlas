---
id: I0818
from: [I0001, I0606, I0778, I0784, I0804, I0807, I0808, I0810, I0811, I0815, I0817, F6427, F6434, F6444, F6454, F6546, F6550, F6595, F6688, F6840, F6850, E05804, E05805]
keywords: [actual histogram, original 4B equations, quadratic coefficient, weighted error, mask list, direct checkpoint, verifier debit]
---

# How far can the residual be localized on the original path?

Retain the extracted histogram using I0817. On arbitrary matching model candidates, including unstable ones, use the same original equations and a stronger analytical test at the column challenge. Determine what must hold simultaneously in the remaining case and how much can be absorbed at the same time-success thresholds. Keep this argument separate from the independent precondition proof using count recoding.

## Local column test

Use the original equations including the signed payment of [I0810](I0810-affine.md). Apply the direct retries of [I0817](I0817-retry.md). Run the proof annotations for every matching model, including an unstable trace. The label totalization in F5878 is fixed on the early candidate. Every algebraic identity used before membership is valid for arbitrary such data. In particular the negative transposes and payment F6688 do not use label stability. Evaluating a choice of representative in the analysis is immaterial to computing the comparison algorithm. The initial and middle goals of I0813 may retain the original stable-label condition.

For a fixed early candidate and column prefix let $M$ be the posted cubic, and $C$ the cubic of the actual occurrence keys, weights and the totalized label function. The target is coverage of every occurrence key and agreement at coefficient two. Before the column response choose a list $L$ of at most $j$ polynomials of degree at most three with coefficient two equal to zero, including the zero polynomial. Take $1\le j\le77$. No mask is sent or accepted from the prover.

On a false target the analytical test charges the following responses $z$.

* Every missing bin has zero weight at $z$.
* If all keys are covered, $M(z)=C(z)+p(z)$ for some $p\in L$.

On missing support the first part has at most two roots by the constant count in an absent bin and the occurrence bound. On covered support the quadratic coefficient of $M-C-p$ is nonzero. This gives at most three roots per mask. [F6851–F6854](../Akita/Q4Masks.lean) prove the price of $3j$ and expose the same question of F6530 on the clean branch. On a stable candidate the zero mask alone supplies the original implication. A single zero mask leaves the original numerical ledger unchanged. Larger lists buy coverage of additional possibilities within the same maximum price of 232 per address.

Use a deterministic list for each candidate and prefix, fixed before varying the answer at that address. A choice made once using the distribution of the algorithm is allowed. An answer-dependent choice on the observed path is not justified. No computation of the list is needed by the verifier, prover or comparison algorithm. The analysis can choose different lists in different projections.

## Simultaneous conditions

For the stated experiment the original residual can be expressed as the probability of a more explicit event. Use the uniform trial measure with admission and long acceptance of I0813. Require an ordinary original certificate surviving both retries with no local losses in either segment, the registered model and a false report. On that certificate use the original equations even when label consistency has not been established. The [Format](../Akita/Q4ColumnException.lean) requires exactly this stronger scope of the replay, and the inclusion of the local analytical test on its column. In place of the unstable-label condition the following can all be required at once.

1. The submitted histogram on its own certified vector has the exact bin totals and gives the posted label evaluation. The header and rotary equations and the screen residual are correct. [F6855–F6856](../Akita/Q4RetainMatch.lean) use the original 18 packets and pole at that very histogram.
2. The modular score equations hold. The range residual entering the implicit prefix is nonzero. The sampled direction residual is also nonzero. The right endpoint equals its true value and is nonzero, while the adjusted left projection differs from the true one. The posted final product differs from the true product. The combined mass and state test has a nonzero residual. [F6857–F6858](../Akita/Q4Endpoint.lean) prove these implications. Here the comparisons use the same early totalization on the entire trace. In particular they do not assume that a word has an integer representative in its intended range.
3. Every occurrence key is covered. The quadratic coefficient is incorrect. The weighted discrepancy of [I0804](I0804-discrepancy.md) is nonzero at a nonzero $z$ and fits no mask in $L$. Some actual row with nonzero histogram weight contributes a different label from the totalized one at its key. There is no quartet of distinct matched column answers with a common mask, even allowing arbitrary different histograms among them. See [F6859–F6860](../Akita/Q4ColumnPath.lean).

Conversely the nonzero weighted discrepancy implies instability by F6429 using the extracted trace identified by F6589. The resulting equality in [F6861–F6862](../Akita/Q4ColumnException.lean) is on the same extraction law with the strengthened analytical test. It neither asserts existence of the event nor gives its probability a numerical value.

Dropping the other conditions only enlarges the probability. For instance bound the mass of ordinary outputs in the actual retry algorithm that have matched bins and total on a false target, with a gap outside $L$. This upper bound uses the law before filtering out any analytical losses. For zero plus up to 76 fixed linear masks it suffices to bound the mass of the corresponding unlisted aggregate slopes. [F6863–F6864](../Akita/Q4Forecast.lean) prove these implications.

## Numerical integration

The column price replaces 3 by at most 231. For the verifier allowance, only the 512 model indices at the root need tighter accounting. Their unfiltered family in [I0811](I0811-profile.md) has size $1046949673839956231392050469602223718400\ge3q$. Each such coordinate has charge at most $1/(3q)$. The entire 512 contribute at most 171 field units. For a verification prefix use the full upper bound even on aborted paths. Leave the other indexed visits, and all author visits at every level, at their prior upper prices.

The single-path completion allowance in field units becomes at most

$$
    7344-3+231+2+2007-512+171=9240.
$$

This fits the prior 9353 for the original mode. Charge the verifier as one additional disjoint bookkeeping entry for the whole path, independent of overlap with the author. The check after expansion reuses the same keys. Only actual keys count for support and the statistical inequality. [F6865–F6867](../Akita/Q4VerifierCredit.lean) check the allowance. Keep the same cutoff of 41, digest resource ceiling and full bundle accounting.

[F6868–F6870](../Akita/Q4HistogramLaw.lean) substitute these results into the comparison parameter of F6796 and F6797. In the formula of I0814, use $A=A_0+U_L$ where $A_0$ is the actual comparison bound and $U_L$ is the probability of the intersection above. A pair takes the mean over both projections. The unfiltered forecast-tail upper bound can replace $U_L$. This is a conditional estimate for the original equations. No bound on the effective number of possible corrections or on the tail for all original histories is inferred from Akita. In the recoded protocol the original condition is absent by F6573 independently of this analysis.

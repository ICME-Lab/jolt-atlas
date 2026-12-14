---
id: I0103
from: [I0012, I0029, I0030, I0038, I0096, I0098, I0099, F0241, F0252, F0253, F0256]
keywords: [Akita, partial evaluation, coefficient packing, axis permutation, ring switching, sumcheck]
---

# Can Akita’s partial evaluations align with points already visited during LLM reduction?

With [coefficient packing](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/field-ring-reduction.md#subring-coefficient-packing-shorter-partials), Akita needs values contracted over some low ring axes and the position axes, with all remaining axes intact. Align these with the order of LLM sumcheck. The question is whether we must recompute the intermediate vectors later.

In the [row-first check](I0099-row-first.md), all weight read points fix the 10 row bits r first, then 10 column bits u and finally four tile bits. By the first fold of the contracted weights at the first u bit, we have consumed 10 row axes and one column axis. Akita uses ring dimension 1,024, subring dimension 64 and 128 positions, consuming four inner axes and seven position axes.

Store weight indices from low to high in the order u[0], r[7..10], u[1..7], r[0..7], u[7..14]. Order the point identically. The remaining components align with six axes u[1..7] and seven axes u[7..14]. Fold the contractions of 38 groups produced by the LLM at the first bit and save them just once at that point. Row processing for selected IDs and matrix contraction itself can retain their earlier order.

Online D and H use the same u up to 24 variables. The first six tables have ring dimension 1,024 and 256 positions. The last table has ring dimension 256 and 2,048 positions. Consume the a low ring bits and p position bits first. Store in the order u[0..a], u[a+p..a+p+6], u[a..a+p], u[a+p+6..24]. The respective values of a+p are 12 and 13. Since the H gate adds 4 to each component, subtract 4 when saving. Unused planes must also have value 0.

Count registration and table read costs. Reusing values at different points, opening with rows and positions still swapped or changing encoding and norms in Fold lacks justification. Responses to unknown ring challenges drawn later inside Akita still come from the original digits.

## What we actually shared

[Akita’s partial evaluation](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/field-ring-reduction.md) is the sum E(b,j)=Σᵢ pᵢ Σₖ uₖ f(b,j,i,k) weighted by equality coefficients pᵢ,uₖ for position i and inner ring index k. We need values before mixing the remaining tile b and subring position j. Reordering the dot products preserves the values. [F0288–F0293](../Akita/Aligned.lean) check the permutation, connection to remaining axes, correction for translation of H and a counterexample to recovering another Fold from the final point alone.

|Group|Extraction point in LLM reduction|Extension field elements retained|
|---|---|---:|
|Weights W for 28 layers and vocabulary|After 10 row axes and the first column round|38×8,192|
|Four D tables and first two H tables|After round 12|6×4,096|
|Final H|After round 13|2,048|

The total is 337,920 elements. Storing both components in [Akita order](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/root-fold-ring-switch.md) takes 5,406,720 bytes. Only the prover retains these values and the proof file excludes them. The [implementation](../../bench/akita-opening-chain/research/qwen-fold/aligned.rs) consumes each group exactly once per request. It checks actual challenge positions, variable counts and basis. For H it subtracts 4 only on 57 planes and verifies zero digits on the remaining seven.

- Register reordered weights separately from the original registration. The verifier supplies points in the same axis order. The model fingerprint is `57eef24203e2836c4c7c6d71041161a9e723590ee93a3b1cad54d7b6df4277a3`. Weight values, tokens, auxiliary values and the Akita schedule stay unchanged. The old registration cannot open this point.
- The [comparison](../../bench/akita-opening-chain/results/qwen3-fold/checks.log) covered standard Akita computation, a check computing both versions and a method using intermediate values alone. All 45 groups and 675,840 prime field coordinates matched for Japanese and English. The methods generated the same proof per request, and a separate process verified 11 and nine greedy choices respectively. The verifier receives no existing weights, actual digit data or intermediate tables. Public auxiliary values remain necessary.
- [Total bytes](../../bench/akita-opening-chain/results/qwen3-fold/summary.csv) were 86,741+9,059,096 for Japanese and 86,723+9,411,176 for English. The first term is the proof proper and the second auxiliary values. Separate registration and public inputs are additional. Changing layout offers no guarantee of matching the original `rows` communication volume.

## Computation eliminated and computation remaining

Standard partial evaluation counts inputs only over the coefficient range represented in each group. Original W had 595,984,384 entries. After reordering, zero-filling the last vocabulary tile gives 596,639,744 entries, an increase of 1.25 MiB. D and H total 117,440,512 entries. All 45×2²⁴ entries need not require products. The change eliminates 714,080,256 multiply-adds of extension field coefficients with integers relative to standard processing in the same layout, or 713,424,896 relative to the original layout. Keeping digits at three bits gives a total input size of 1,138+42 MiB for this layout. Actual bus traffic may fall by a different amount.

We used actual points and inputs for [Japanese](../../bench/akita-opening-chain/results/qwen3-fold/partials-jp.csv) and [English](../../bench/akita-opening-chain/results/qwen3-fold/partials-en.csv) on an Apple M3 Pro. Medians over 12 runs of the [isolated GPU experiment](../../bench/akita-opening-chain/research/qwen-fold/partials.mm) were 13.378 and 13.506 ms to recompute W, 1.762 and 1.757 ms for D and H, and 0.0525 and 0.0526 ms to store all groups once intermediate values were ready. For the last comparison, W came from actual row projection, while D and H used independently computed values restored to original coordinates. Storage time excludes these preparations, LLM reduction, commitment and subsequent Fold.

The initial weight reordering alone took 18.028 and 18.479 ms. Repeating it every time could erase the savings. [I0105](I0105-shared-source.md) uses one resident weight table to avoid a second layout. Opening still uses original tables to respond to later sparse challenges. The first recursive witness still has 207,122,432 coefficients. See also [connections to prior work](I0104-prior-work.md).

---
id: I0231
from: [I0230, I0039, I0040, I0050, I0105, I0112, O0081, F0047, F1568, E01936, E01937, E01939]
keywords: [Akita Fold, response admission, shared nonce, uniform signs, subgaussian tail, fp64, integer projection, memory traffic]
---

# Does one fresh model scan suffice after the partials are fixed?

In the [single-root catalog](../observations/O0081-bank-points.md) the sparse response has 2²⁵ signed coefficients and the nine balanced radix-eight digits admit [−76,695,844,57,521,883]. This differs from the range of the accumulator. If the nonce is rejected, an implementation may need another traversal of a compressed 232 GB source. Estimate this risk for the honest first model Fold at this geometry alone.

Use [the unfiltered sign bits](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-challenges/src/sampler/stream.rs#L1-L25), the [Linf route for packing](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-params/src/layout/params/precommitted.rs#L530-L546) and the [actual admission predicate](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-cpu-backend/src/opaque/fold.rs#L409-L425). Condition on all unsigned positions. Model the fresh squeeze as independent uniform bits, with the source fixed before them. Each coefficient receives at most 373 × 32 × 31 terms. Its weights, including negacyclic signs, have magnitude at most 4095. The same sign is shared across many output coefficients. A union bound over the joint sign experiment [F0047](../Akita/Signs.lean) accommodates this dependence. Keep the exact admission test regardless of the estimated risk.

For the earlier scan, center each prime-field coordinate in the signed interval and decompose it into a balanced low word and an integer high word at radix 2³². Check whether four binary64 dot products can replace the six used by [the wider diagnostic](I0228-maverick-routes.md) on 1024 rows. Require true binary64 inner products and exact modular recombination. Include ±2³¹ in the bound on the high word.

This does not give a resampling bound for the entire PCS, a soundness estimate, a proof of random-oracle instantiation or a bound for a model selected after the draw.

## Conditional bounds

[F1571–F1573](../Akita/ModelResponse.lean) bound the two centered limbs and each absolute sum by 2⁵³−2⁴¹ and give exact integer reconstruction. [F1574–F1576](../Akita/ModelResponse.lean) bound the fraction of uniform sign assignments that can require a rescan by 2⁻³⁵⁸ under the stated fixed-weight hypotheses. For each output the sum of squared coefficients is at most 6,204,807,554,400. The sign-cube argument counts all 2²⁵ outputs at once. Each output can include the sign flip from a wrap in its fixed coefficient. It cannot choose its coefficient adaptively. These [axiom reports](../../bench/akita-opening-chain/results/single-root/response-axioms.log) cover the arithmetic and counting lemmas.

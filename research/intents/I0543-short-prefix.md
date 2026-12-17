---
id: I0543
from: [I0001, I0406, I0432, I0435, I0519, I0521, I0522, I0523, I0525, I0532, I0533, F3039, F3498, F3499, F3500, F3504, F3505, F3514, O0213, O0238, O0243, O0248, E03813, E03814, E03816]
keywords: [Qwen3-0.6B, integer residual, discrete divisor, propagation, multiple precision, sampled generation, model capability, fixed histories]
---

# Does the shorter exact prefix preserve the ability to solve tasks?

The [single refinement](../observations/O0248-level-history.md) kept all inputs, rounded V, h=10 attention and h=8 FFN directions. It removed four bits of residual precision relative to replay and left very few long normalization rows. All directions depend on the complete prior prefix of residuals. A small probability displacement under supplied histories leaves open what happens after following a changed prediction. Use [the prior task protocol](../observations/O0213-quality-confirm.md) to check that separate question. Do not charge generation lengths to the fixed proof workload. No task threshold is a specification.

## Integer evaluator

For a single 1024-coordinate row X with unit 2⁻³⁴ put Z=‖X‖²+4295·2⁴⁶. Use R=32·2ʰ. Pick the first [ladder](I0522-radius-ladder.md) divisor b with b²(R²+256)≥Z. At positive predecessor a check a²(R²+256)<Z. At b choose H with −b≤2(X−bH)<b coordinatewise, including negative ties. The sign test is exactly

    Z ≤ (bR)² + ‖X−bH‖².

If it fails test the next divisor. The separation in F3514 makes a third candidate unnecessary for an interior bracket. At b=65536 test the upper inequality directly. The h=10 zero vector belongs at this boundary. In any implementation also check the actual final result.

Split each nonnegative argument x<2⁵⁵ as 2²⁴u+v. With m=2uv and r=v²+2²⁴(m mod 2²⁴), the two radix-2⁴⁸ pieces of x² are u²+⌊m/2²⁴⌋+⌊r/2⁴⁸⌋ and r mod 2⁴⁸. A full sum of 1024 squares with |Xᵢ|<2⁴⁸ and the stabilizer stays below 2¹⁰⁷. The low pieces can be summed in 64 bits before a carry. For an interior bracket with trial at most twice the preceding failed divisor the scaled arguments fit the same square. Explicit checks on trial widths, interval endpoints and ties keep a floating seed outside the definition. Abandon a run if a guard fails.

[F3651–F3657](../Akita/ShortPrefix.lean) and [axiom audit](../../bench/akita-opening-chain/results/short-prefix/axioms.log) give these integer identities and bounds. Independent direction checks must still cover the implementation. Keep the complete fixed histories and comparison with the original checkpoint. The public proof of this model, an integer lift for other inputs and cross-model generalization remain open.

[O0258](../observations/O0258-short-prefix.md) gives exact direction agreement on the fixed panel and 660 eligible successes on the separate generation panel. This supports using once24 as a provisional numerical comparison while testing other procedures. The reuse, uncertainty and missing proof handoffs still matter.

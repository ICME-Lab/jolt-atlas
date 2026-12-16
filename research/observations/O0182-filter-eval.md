---
id: O0182
from: [I0087, I0147, I0266, I0443, I0460, I0461, I0462, F3157, F3163, F3170, O0005, O0008, E03272, E03273, E03283, E03284, E03286, E03287]
keywords: [divisibility, binary filters, challenge order, adaptive list, Qwen3-0.6B, RMSNorm, projection cost, sparse corrections]
---

# The integer test needs little communication but many direct additions

## Tiny exhaustive controls

With b=3 and p=1009 enumerate both row and both column words for [seven matrices](../../bench/akita-opening-chain/results/filter-eval/exact.csv). No challenge sampling. For each coefficient the shortest signed representative determines whether any answer is possible. Set K=3 Σᵢ floor(‖Wᵢ‖₁/tᵢ). The integral example passes all 4096 pairs. The largest count among the six false examples is 960, below 1024 by [the count](../intents/I0461-filter-count.md). A single nonintegral half already attains 960. The two corresponding words are independent, and at least one of them must vanish.

Two controls break the hypotheses. At p=101, t=50, W=−1, K=4 and b=2 all 16 pairs pass because the false quotient looks like 2 in the field. The single-row lift would require 402 < 101. For t=2, W=1, K=2 at the same p and b, compare all 125 possible three-coefficient lists on each pair and all 101 evaluation points. The [best response before seeing the point](../../bench/akita-opening-chain/results/filter-eval/order.csv) passes 725/1616 joint challenges. Letting it follow the point raises this to 1304/1616, above the bound of [F3170's argument](../intents/I0462-filter-eval.md) specialized by hand to two bits.

## Old inputs under a new cost hypothesis

Recover all [57 energies per live position](../../bench/akita-opening-chain/results/filter-eval/stages.csv) and sparse high counts from the [Q10 archive](../../bench/akita-opening-chain/results/normal/public.tar.xz). Cross-check both extrema of the root, maximum energy and both counts with the [p54 scan](../../bench/akita-opening-chain/results/normal/residual.csv). The packets have 64 padded rows. Apply the proposed v16 formula for t to these archived energies to estimate signal ranges. This changes neither the old trajectories nor the old proofs.

| Post-attention subset | Live rows | t range | X high payload | Proposed coefficients |
|---|---:|---:|---:|---:|
| p54 | 1512 | 15…27947 | 14328 B | 2056 B |
| p54-jp | 728 | 15…26575 | 9340 B | 2056 B |

Use A=4362076160 and b=129. [One band suffices](../../bench/akita-opening-chain/results/filter-eval/archive.csv) on each of these cases. Only raw high records and coefficients are counted. Both candidate representations still include two full words H and either the low state or a signed δ. Actual proof sizes include authentication and the rest of the circuit.

## Scale

At 57·1024 rows of width 1024 and 1≤t≤2²², three factor-256 bands suffice, since 2·129·58368·256·A+129·A=16816195280704634880 < 2⁶⁴−59. The [arithmetic screen](../../bench/akita-opening-chain/results/filter-eval/cost.csv) gives 6168 coefficient bytes but 4340740608 expected direct integer additions. For length n and weight k columns, a convolution coefficient involves at most k terms since a fixed nonzero column bit selects at most one row bit. This also holds for differences of row words. Length 256 with 30 ones minimizes direct additions on the grid at 2756837376. It needs 9216 bytes in three bands. This support refinement and the unequal-length accounting are separate from the full-alphabet Lean specialization.

These are estimates for one algorithm. They omit sampling, reduction to Akita points, real packing, verifier work, memory traffic and time. Defer the residual use until an independent source can disappear or the work can be shared. The integer test can be used elsewhere when actual quotient data are expensive.

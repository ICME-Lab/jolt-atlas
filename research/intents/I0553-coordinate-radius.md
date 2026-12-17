---
id: I0553
from: [I0001, I0168, I0432, I0446, I0447, I0474, I0505, I0516, I0521, I0522, I0523, I0544, I0546, I0550, I0552, F3039, F3242, F3499, F3500, F3504, F3505, F3513, F3514, F3515, F3711, F3721, F3724, O0234, O0240, O0254, O0255, E03877, E03878, E03882, E03884, E03885, E03886, E03887]
keywords: [discrete score, coordinate bound, one broadcast bit, signed byte, normalized direction, radius ladder, adaptive scale, Akita]
---

# Does a byte need an outlier directory?

[The factored direction](I0552-factor-direction.md) uses A=RN(H/61), with H=RN(X/d). On the [frozen rows](../observations/O0255-factor-direction.md) all 550 out-of-range bytes are +133 at channel 35. Two different ideas avoid an index, even for arbitrary concentrations.

## Keep the numerical rule

At radius 8192 and norm limit 8209 all coarse codes are between −135 and 135. A signed byte can hold A−b for b=−7 when every A≤120. Otherwise choose b=8. Some A≥121 implies a corresponding H≥7351. A channel with A≤−121 would cost another 7351² in the same norm, which is impossible. Thus a single bit suffices for an entire row. The public correction is independent of channel. The prebound correction costs at most 8K on a multiplied word for multiplier mass K. Reconstruct A in every use. The bit need not be canonical. An honest encoding exists by the norm, while the soundness bound on the correction uses only its two allowed values.

## Change the gain scale

At a passing [upper score](I0521-discrete-radius.md), the scores of both ±R eᵢ are nonpositive for each coordinate i. A nonnegative stabilizer gives |Xᵢ|≤dR, hence |Hᵢ|≤R by nearest rounding. The coordinate bound is tighter than the bound on the norm. A previous prefix can also use the norm bound d(R+1) for R≥128 by the bracket. Apply these consequences after the row has been certified.

Choose R=32·243=7776 instead of 32·256. Then |A|≤127 and no public bias is needed. Similarly R=32·121=3872 permits |A|≤63. Fold 1/243 or 1/121 into the input gain instead of 1/256, and adjust the output denominator. This changes the arithmetic and calls for quality comparison. Check actual decompositions as a smaller contract need not improve a plan. The [two-digit matrix update](I0546-direction-grid.md) still needs the registered envelopes at the chosen units.

## Spacing

For the [measured ladder](../observations/O0255-factor-direction.md), d≤65536(d−a) on adjacent cells. Since d+a≥2a, even R=2897 suffices to ensure a²(R²+256)<d²R². This preserves the two-trial rule at both candidate radii. Keep the separate relative-gap test for the lower radius estimate and use the actual gap when it fails. In particular the embedding can have a separately shifted ladder without changing the later carry. Check the energy window and the upper reach as well.

[F3726–F3733](../Akita/CoordinateRadius.lean) and the [axiom audit](../../bench/akita-opening-chain/results/coordinate-radius/axioms.log) establish the one-hot tests, earlier prefix bound, two smaller radii, the original-radius broadcast bit and sufficiency of two adjacent trials. The bias is an existence statement for honest rows. Account separately for a checked bit in the transcript.

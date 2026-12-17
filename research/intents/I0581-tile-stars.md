---
id: I0581
from: [I0001, I0099, I0154, I0230, I0248, I0253, I0433, I0436, I0443, I0456, I0529, I0533, I0542, I0559, I0565, I0567, I0568, I0570, I0575, I0578, I0579, I0580, F2970, F3023, F3110, F3111, F3112, F3113, F3114, F3115, F3116, F3563, F3581, F3649, F3822, F3832, F3833, F3852, F3853, F3854, F3857, F3881, F3882, F3883, O0268, O0271, O0276, O0279, O0280, E04052, E04074, E04075, E04084]
keywords: [Qwen3-0.6B, common model point, tile axis, star opening, cubic row, shared projection, virtual FFN, attention output, one scalar, Akita]
---

# Can the tile products use the same rounds as the score stars?

[The deferred update](I0575-deferred-updates.md) needs the actual operands of 224 output matrices. Disclosing them in full would cost over 42 GB across the measured histories. In [the joint column](I0580-joint-column.md), each hidden site now has a Gate address and one mixed Up times one mixed Down. An attention endpoint has only the centered values and diagonal to multiply by O. Project all occurrences before the final model rounds. Seek a reduction to the underlying H and V and one model point.

## Collect the actual address and weight claims

Assume all early trace and model data fixed, correct layouts and public support. Fix every occurrence terminal, the late table, score claims and constants before combining independently required tests with fresh tags. Preserve any coefficient inherited from an earlier test. In particular z² multiplies all the outside terms of the column identity, including the stars and the diagonal. A single false assignment of a known total between independent uses must still be checked. The address and occurrence projections use the actual coordinates from their reductions.

Use 84 FFN tiles with linear Up U=U₀+zU₁, transposed Down D=D₀+zD₁ and raw Gate G, and 56 attention tiles with D=O transposed. Pad to 256. Each has 1024 inner rows i and output channels j. The projected right side Bᵦ(i)=Σⱼ cⱼ Dᵦ(i,j) uses the same chronological direction c. All task-specific scales can go in the other factor. For a given tile let ℓ index its occurrence terms. Time weights a,b can differ, including masks and the original time and suffix factors. Let h,k be arbitrary known row weights, separate for each term. Write

    Pᵦ(i) = Σℓ hᵦℓ(i) Σⱼ Aᵦℓⱼ Gᵦ(i,j)
    Qᵦ(i) = Vᵦ(i) + Σℓ kᵦℓ(i) Σⱼ Cᵦℓⱼ Uᵦ(i,j)
    Aᵦℓⱼ = Σₜ aᵦℓₜ Hᵦ(t,j)
    Cᵦℓⱼ = Σₜ bᵦℓₜ Hᵦ(t,j).

For attention the G and U terms are absent. Vᵦ(i) is a linear form in the actual V sources. It includes the mass times the diagonal and each weighted difference at its actual, unwrapped causal pair. Contract the query-head address into the correct shared value head. Keep the original β and p multipliers and the separately mixed occurrence weights in these forms. A fixed mask can always be decomposed into enough terms. For Gate, choose chunks and padding so each block supplies a short separable list. If a fragment cuts a tile or a time axis, the resulting term count is a real cost. The score-gap address c_shift−Q·K−displacement still requires the causal product proof. Its projected equation may be checked independently.

After subtracting the known portions and keeping the [tied vocabulary stars](I0568-star-opening.md), the target has the form

    S + Σᵦᵢ (Pᵦ(i) + Qᵦ(i) Bᵦ(i)).

S is the sum of public-direction dot products built from the same vocabulary as the embedding and exact scores. For a private direction its later authentication is required. A separate dense vocabulary claim remains as in [the original readout](I0565-vocabulary-proof.md).

## Fold the tile axis before the inner row

Send just the combined quadratic messages for the star and tile axes. Interpolate each of P,Q,B as its own vector over b. Only the first two star factors receive the star challenges. Whatever share of rounds overlaps, each round uses fresh randomness after its combined message. If one reduction has fewer bits, postpone it through the unmatched rounds as in I0575, then use the last bits for it. A Boolean corner takes only a multiplier, even when that multiplier vanishes.

Let s be the resulting tile weights, including padding. Separately carry the factor from the unmatched rounds, multiplying it into the P and Q sides. Below it is implicit. At a Boolean row i, the remaining update part is

    Σᵦ sᵦ Pᵦ(i) + (Σᵦ sᵦ Qᵦ(i))(Σᵦ sᵦ Bᵦ(i)).

All cross terms are intentional. It is at this point that the h and k products on the left must be expanded again. In each of ten row rounds interpolate every h,k and its corresponding raw projected dot separately. The first sum has degree at most two. The second has degree at most three, since the entire right factor is linear. The star selector times the model read stays quadratic. Send the combined zero endpoint and the two higher coefficients. Charge at most three exceptional challenges on a false total at each row. This works with many distinct fraction endpoints. It needs no division by a row weight, equal challenge across different occurrences or nonzero mask.

## One scalar and the common channel

At row r write A′ᵦⱼ=Σℓ hᵦℓ(r) Aᵦℓⱼ, and C′ analogously with k. Use the r projection of each matrix. The terminal is X+Y Z. X contains the star and Gate terms, Y contains the V and Up terms and Z is the s-weighted projection of D at r,c. Receive just one scalar d for Z, then draw λ. Check

    goal + λd = X + dY + λZ.

The [one-error bound](../Akita/RoutedFFN.lean) applies even when Y or d vanishes. Expand all three linear forms in the original tile coordinates. The model channel check now has a sum over j,b of

    sᵦ (A′ᵦⱼ Gᵦ(r,j) + d C′ᵦⱼ Uᵦ(r,j) + λ cⱼ Dᵦ(r,j)).

Add the score, embedding and dense terms with their own ordinary masks. Delay d times the s-weighted V expression through the channel rounds, or attach it to a fixed corner. Merge dense checks after binding their own claims. Each channel round is quadratic. At q the model reads are all at (r,q), with physical channel bits first. Reconstruct U and D from the original digit openings with z. Never use a weighted sum of model evaluations as a replacement for all their individual registrations.

After these reads the remaining terms are linear in H and V. For example Gᵦ(r,q) multiplies Σₜ (Σℓ hᵦℓ(r) aᵦℓₜ) Hᵦ(t,q). All these final values and the earlier hₛ at p,c have to reach the same early sources. Include the trace openings, every count, unused slot, degree, pole and mixture loss, transcript order and all integer checks before any claim about end-to-end inference. The 625-tile count still omits QKV and other fixed parameters.

## Competing costs

Compare binding all right scalars after the row, reducing tiles after the row and reducing them within the star rounds. The last choice can save communication while doing more arithmetic. It asks the author to reduce 140 vectors of length 1024 and revisit the h,k factors. Retain the original time-dot projections when inexpensive. Count their recomputation when discarded, any split needed by the memory limit and the number of mixed endpoint terms. A timing comparison requires the real CUDA workload.

[F3884–F3890](../Akita/TileStars.lean) and the [axiom audit](../../bench/akita-opening-chain/results/tile-stars/axioms.log) check the shared quadratic and separate cubic messages, the three-root bound, contraction of all the row directions and the time query, and give a counterexample to interpolating a product directly.

[O0281](../observations/O0281-complement-rows.md) compares early and late tiles at the actual owner cardinalities. The [aligned case](I0582-complement-rows.md) permits collapsing hidden time directions before reducing the model. Where the earlier columns cannot supply it, keep the separate-weight argument and count the extra projections.

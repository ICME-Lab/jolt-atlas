---
id: I0273
from: [I0001, I0119, I0229, I0230, I0231, I0234, I0236, I0248, I0253, I0266, O0087, O0111, O0113, E00541, E00565, E00576, E02219, E02220, E02221, E02222, E02223, E02224, E02225]
keywords: [systematic code, small alphabet, fixed weights, sampled rows, matrix multiplication, shared projection, Akita, model registration]
---

# Can short integer projections replace full scans of registered model weights?

The [early sampling study](../../bench/akita-opening-chain/weight-sampling.md) starts with a FlashProve claim on which every client has fixed the vector to be checked. [Brakedown](https://eprint.iacr.org/2021/1043.pdf#page=13) uses column sampling. [Integer MDS matrices](https://doi.org/10.4230/LIPIcs.APPROX/RANDOM.2021.33) motivate considering small generator entries. Here the statement is over the Akita extension. Integer nonsingularity alone would not guarantee rank there. Allow a distance loss and count the fraction of entire matrices which fail. No other polynomial commitment scheme is needed.

## Which vector is fixed before the draw?

Let Wₕ be a registered n by mₕ weight matrix. Group only output rows sharing the same right input. In [the early reduction](I0253-early-inputs.md), Xₕ is the vector of evaluation weights at the local column point qₕ, common to all recipients. A recipient's own projected activation is already a scalar. Include that scalar, the position factors and the role weights in Lₛ(h,i). Let Uₕ=Wₕ Xₕ. For each slot s the remaining claim has form

    vₛ = Σₕ Σᵢ Lₛ(h,i) Uₕ(i).

Require these inputs, coefficients and claims to be fixed through the earlier checks. Use one of two orders.

- Reduce the layer index h by quadratic sumcheck with common draws r. The endpoint is Σᵢ Lₛ(r,i) Y(i) for Y=Σₕ eq(r,h) Uₕ shared by all slots. Bind Y before sampling one common set of rows. A public Y costs n extension elements. An Akita commitment instead requires an additional opening and proof of the linear reads. The projected vectors must actually be produced. The ordinary [22-vector shortcut](I0248-reunite.md) can discard necessary information if it mixes rows with different inputs.
- Bind each Uₕ before its own sample while Wₕ is resident. Draw only after all statements that could affect this layer's residual have been fixed. This permits generating sampled rows in place and retaining just those rows. It requires separate binding cuts. For example one could use [independently committed groups](I0236-layer-groups.md) with a joint opening. A sum of unauthenticated partial images does not fix its prefixes.

For the two routed families, gate and up have n=16384 and down has n=5120. They may share samples across layers within each family in the first order. Together their Y costs 344064 bytes before framing. Disclosing all 24 pairs of Uₕ costs 8257536 bytes per reader. The direct down contribution uses a different X and stays separate. Keep the previous model route for all remaining matrices. Neither construction eliminates the earlier resident projections. A workload with a different layer layout or few output rows may favor the existing route.

## A small alphabet in the proof field

Take the systematic matrix G consisting of n identity rows followed by P independently generated parity rows. Each entry of a parity row is independent and uniform on Q distinct field values. Authentic public generation is necessary. Fix h=n−1+b with b≥1. The [setup count](../Akita/CodedRows.lean) bounds the fraction of matrices admitting any nonzero vector x with at least h zero coordinates of Gx by

    binom(n+P,h) / Q^b.

Select h zeros including every systematic zero. If t coordinates of x are nonzero then t−1+b of the selected rows are parity rows. On those rows the column of the first nonzero coordinate lies in the span of the other t−1 active columns. Fix all entries except this column on these rows. The intersection of that span with the alphabet grid has at most Q^(t−1) elements by projection onto a row basis. Count the possible position sets. This allows x to depend on G, even when its coordinates are arbitrary elements of the extension. The earlier basis-count argument paid for many ways to choose a basis of the same set.

On good setup, freeze the discrepancy Y−Σₕ eq(r,h)Wₕ Xₕ. Partition the n+P rows into k equal-sized buckets, with independently uniform one-per-bucket draws. The fraction of query tuples missing a fixed nonzero error is at most ((h−1)/(n+P))^k by the arithmetic-geometric mean inequality. Reusing a draw across buckets or letting Y depend on it is outside this count. The setup loss is paid once for a shared matrix. Repeated or adaptively composed comparisons and other arguments have their own losses. Apply the bounds separately for each distinct code.

## What is authenticated?

For each selected row g the comparison is

    g·Y = Σₕ eq(r,h) (g Wₕ)·Xₕ.

Form a fresh linear combination of these equations after sampling. An independent projection can charge a changed vector of sampled values at most one field unit if their actual residuals were fixed. A sumcheck may reduce the dot product with the selected registered rows to a common point, accounting for the physical slab masks and each Xₕ. Check the left side by reading Y or by batching it with the Lₛ reads after binding the separate claims. Pin G, the model, shape, layout, table registration and any public indices independently of the opening. The Akita opening alone cannot certify registration.

For signed weights of magnitude at most 4095, a six-bit signed parity row has magnitude at most 2146959360 in each column. A centered low 16-bit word and a signed high 16-bit word suffice, with linear reconstruction. For the alphabet ±1,…,±256, require W fixed before setup and check every parity value. Conditional on magnitudes, the fraction of sign assignments producing any magnitude at least 2147450880 among at most 2⁴⁰ entries is at most 2⁻¹⁴³. Abort this route on overflow. Do not condition the soundness count on unbounded retries. The [axiom report](../../bench/akita-opening-chain/results/coded-rows/axioms.log) covers the counting, sampling, projection and shortness results. The probabilities describe ideal public randomness, without a claim about expanding a short seed.

## Cost of moving the work

Use a registered outer contribution per candidate only if the choice occupies complete physical inner blocks. Otherwise combine partial inner images first and redo the intervening decomposition and the outer work. Charging one outer image per logical row regardless of its position would repeat [the earlier mistake](../events.md#L593). Compressed commitments are not additive. With very wide projected integers the carry into the next digit is also nonlinear. The sum of existing inner images of W generally does not produce the image of balanced digits of gW.

Price the full registration and pin distribution, candidate storage, the integer products needed to regenerate selected rows, retained projections, proof cost of Y and online model work separately. Compare a full-field systematic interpolation control, this small-alphabet code and the ordinary common opening. Include the dense model, a smaller model and changes in output width. The sampled route only matters where these costs and the dependence on client count justify replacing a complete read.

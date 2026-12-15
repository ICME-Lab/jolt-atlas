---
id: I0301
from: [I0001, I0008, I0011, I0023, I0039, I0053, I0111, I0236, I0253, I0265, I0266, I0273, I0296, I0297, I0299, I0300, F2071, F2078, F2080, F2081, F2085, F2096, F2097, F2102, F2105, F2106, F2107, F2109, F2112, O0087, O0099, O0113, O0115, E02427, E02432]
keywords: [integer projection, selector energy, weight distribution, signed digits, orientation, public images, retained bytes, matrix product]
---

# When do narrow digits reduce the total price of a mixed projection?

Use the two orientations and factored masks of [I0300](I0300-mixed-orbits.md). Close three gaps before using retained bytes to select a construction. A candidate can shift work onto a contraction which no longer uses the first projected vector, into a more expensive convolution of the source or into image registration.

## Feasible uniform planes

For one orientation write n=ga and m=hb, with S=ab. Let t be the number of independently required ring comparisons. Require the [integer ball count](I0299-selector-energy.md) to have t-th power at least 2¹²⁹. For each S,t and coefficient cap, choose the least squared radius k sufficient for this count. Check 8A²<p for the effective absolute bound A. Use the largest digit cap C with gkC²≤4571136. If C is positive, use B=2C+1 and the least d for which Bᵈ≥2M+1, with M an absolute bound on the input. This uniform choice suffices before looking at the actual support. Each family has at most 2³⁰ intended projected words over its layers. The two together can use [the sign bound](I0297-adaptive-orbits.md).

Increasing k while holding the other parameters fixed cannot decrease d. All caps together cannot improve on the unrestricted k at the same S,t for this objective. Selectors with the same squared radius and fewer nonzero coefficients may substantially improve work. Repetitions beyond 129 cannot enable a new k, because any nontrivial alphabet has size at least two. With n≥1024 and a≤S, k>4571136 S/1024 leaves no nonzero uniform digit. These cutoffs only concern the uniform bound. Exclude heterogeneous alphabets, unequal radices, changing layouts across layers and sharing a comparison across families in the first screen.

## What the data can change

At the ℓ-th remaining word u=floor((w+floor(B^ℓ/2))/B^ℓ), charge one plane on each orbit with any nonzero u. For each of the g blocks on an orbit, sort the S squared values of u in descending order. Bound the weighted energy with a mass budget k, positive coordinate costs at most A² and no further restrictions. For q,r=divmod(k,A²), the largest value is A² times the sum of the first q squares plus r times the next square when r>0. Moving any available mass from a smaller value to a larger one cannot hurt the maximization. Equivalently use the next square as threshold τ in

    Σᵢ mᵢ uᵢ² ≤ kτ + A² Σᵢ max(uᵢ²−τ,0).

Sum the bounds over g. Stop if the total is at most V=4571136. Otherwise pay a low digit in [−C,C] and pass to the next upper word. Keep each complete orbit exactly where the authenticated listing puts it. This positional rule remains valid even if a few blocks contain all outliers. Given only total squared mass H, the number failing at this level is at most

    floor(A² H / ((V+1) ((B^ℓ+1)/2)²)).

Indeed, failure implies A²Σuᵢ²≥V+1 within that orbit. Apply [the upper-word inequality](../Akita/AdaptiveOrbits.lean) before summing the disjoint contributions. A mass bound larger than the number of available orbits is uninformative.

## Distinct charges

The full planes cost P+Z=16nb+2tdam bytes per layer for live scalar partials and projected shorts. Charge t d min(S,k) n m direct coefficient products as an upper bound, even when some are additions or zero. For one illustrative linear inner map, let an aligned block hold D times pos words and have ρ output polynomials of D coefficients. Give every layer and family its own integral number of blocks. With identical positions across repetitions the input images require

    8ρD g ceil(dam/(D pos))

bytes per layer, and the t projected images need the same expression with g replaced by t. A shift by one in an S-orbit is a shift by D/S inside an aligned ring polynomial. The low and high digit lists must respect that physical permutation. Additional constraints can include choice of decomposition, padding, setup reuse across groups and data-independent sampling. Identify the actual schedule before treating this image price as attainable. Account separately for all reads, the outer decomposition, authentication of those images and binding each proposed partial before the draw.

For the numerical comparison use the [two existing matrix shapes per model](../../bench/akita-opening-chain/results/coded-rows/comparison.csv). Separate the left projection with b=1, which can reuse the first contraction under the hypotheses of F2107. Neither a cheap left layout with b>1 nor the transpose of a right layout proves that those hypotheses hold. The arithmetic in this question covers two families under a common-mask assumption. It cannot establish a complete model proof or its speed.

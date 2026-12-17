---
id: I0540
from: [I0001, I0145, I0154, I0216, I0272, I0286, I0437, I0440, I0443, I0465, I0532, I0534, I0536, I0539, F0534, F0663, F0664, F0665, F0945, F0949, F0953, F0956, F1810, F1811, F2975, F2979, O0184, O0214, E03797, E03798, E03799, E03803]
keywords: [cubic probe, reciprocal check, irreducible polynomial, random fingerprint, weighted histogram, fraction tree, finite field, subfield arithmetic, LogUp]
---

# Can a degree-three denominator make a single weighted lookup tree cheaper?

The [earlier pair of tests](I0216-two-points.md) shares a bottom level. [Mixing them](I0437-mixed-poles.md) reduces the number of trees, with a quadratic calculation on every key. [Transferring the pole higher](I0465-pole-transfer.md) adds other products. Revisit the family of rational functions itself. Keep every position and the exact same model arithmetic. The [measured concentration of work](../observations/O0184-program-review.md) suggests a saving here could apply both to activation and to attention. Compare [Rabin's irreducible fingerprints](https://www.cs.cmu.edu/~15-749/READINGS/optional/rabin1981.pdf#page=3) and [logUp-GKR](https://opencryptology.org/2023/1284/versions/20260510T120040Z.pdf#page=3).

## A single comparison

Fix the keys g, the occurrence weights w and the late submitted histogram c on the allowed domain. For every distinct key x in their union let r(x) be the sum of its occurrence weights minus the submitted entry extended by zero. Assume this vector over E of size q=p² is nonzero. This premise includes the effect of any earlier [guard and column draws](I0272-column-lookup.md). A missing key whose aggregate weight vanished earlier would need to be charged there.

Choose θ uniformly in Fp³ outside Fp. View this set and E in Fp⁶ for analysis. Use the monic cubic P with roots θ, θᵖ and θ^(p²). Its coefficients A,B,C below the leading term are in Fp. No element of E can be such a root. Independently draw a,b uniformly in E. Use K(x)=x²+ax+b. Test

    Σ occurrences w K(g)/P(g) = Σ allowed x c(x) K(x)/P(x).

There are no divisions by zero even for dishonest E keys. No prover expression over Fp⁶ needs to be authenticated. Calculating the coefficients can use just Fp³. For honest base-field keys the denominator at every node of the upward fraction tree belongs to Fp. Downward evaluations at general multilinear challenges can leave Fp.

## Counting the bad roots

Write Sⱼ=Σₓ r(x)xʲ/P(x) for j=0,1,2. The left minus right is S₂+aS₁+bS₀. A nonzero moment vector costs at most 1/q. When all three vanish, so does

    Σₓ r(x)/(θ−x) = −(θ²+Aθ+B)S₀ − (θ+A)S₁ − S₂.

Clear precisely the distinct linear denominators. The resulting nonzero polynomial of degree at most D, the number of distinct keys minus one, has at most D roots among the p³−p choices, even when three of them give the same cubic. With N slots and M allowed keys this gives conditional ideal error

    1/q + D/(p³−p) ≤ 1/q + (N+M−1)/(p³−p).

At p=2⁶⁴−59 for up to 2⁴⁰ keys the extra term is below one eight-millionth of 1/q. This conditional error can exceed the squared degree bound of the unmixed pair. Account separately for earlier tests, reductions, source binding, PCS security, transcript conversion and composition. In particular the GKR leaf must still enforce the true address and weight.

## At the leaves

Use the ordinary merge on N=wK(g), D=P(g). After fixing both projected siblings draw ρ and use

    N+ρD = K(g)(w+ρ(g+A−a)) + ρ((B−b−a(A−a))g+C−b(A−a)).

The last sumcheck needs at most degree three in the folded inputs, with the equality polynomial handled separately. It ends at just two ordinary reads. Compare the [gap cache](I0440-pole-cache.md) including the cubic finite differences, the extra degree, the cheaper first folds and the cost of restoring true terminal values. The distinction between a prime-field denominator and a general extension-field numerator is a property of honest inputs only.

[F3626–F3634](../Akita/CubicProbe.lean) and [axiom report](../../bench/akita-opening-chain/results/cubic-probe/axioms.log) cover the projected gate, moments, finite counting and histogram conditional on the stated root and sampling assumptions. No speed claim follows from reducing the tree count.

The [finite-field construction](I0541-cubic-sampler.md) now instantiates the family for every prime p with coefficients in the bottom subfield. Check the implementation cost of this comparison against the original and mixed schedules.

The [public FFN test](../observations/O0251-probe-cost.md) found a slower warm prover in every comparison with shared and higher communication. Retain the algebraic result for situations where the prime-field denominator serves another purpose.

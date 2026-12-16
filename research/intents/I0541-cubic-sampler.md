---
id: I0541
from: [I0001, I0051, I0145, I0272, I0343, I0437, I0540, F0049, F2396, F2400, F3631, F3633, F3634, E03799, E03803, E03804, E03805]
keywords: [Frobenius, cubic field, prime subfield, quadratic extension, irreducible polynomial, sampling, weighted lookup, rational comparison]
---

# Does every quadratic comparison field admit the cubic test?

An earlier [obstruction to cubic dictionary compression](I0343-cubic-keys.md) used the fixed points of Frobenius. Here it is useful that the probe denominator has no zeros at all in the comparison field. [The sampler](../Akita/CubicSampler.lean) discharges the field and root assumptions of [the single-tree test](I0540-cubic-probe.md) in the ideal experiment.

For prime p, take E of size p² and H of size p³. Embed both in a field of size p⁶. Choose θ uniformly from H outside the prime subfield. The draw population is p³−p. Frobenius cycles θ, θᵖ and θ^(p²) without fixing θ. Its square fixes the image of E, so none of the three lies in that image. The coefficients of

    P(X) = (X−θ)(X−θᵖ)(X−θ^(p²))

are fixed under Frobenius. Thus they can be represented by the same integers in either field. Sample the two lower coefficients of the monic quadratic numerator independently in E.

[F3635–F3642](../Akita/CubicSampler.lean) and the [axiom audit](../../bench/akita-opening-chain/results/cubic-sampler/axioms.log) give a family with the stated size, no poles and the bound 1/p²+(N+M−1)/(p³−p) for any fixed false weighted histogram of N occurrences and M possible table entries. [F0049](../Akita/Carrier.lean) supplies primality for 2⁶⁴−59. The result permits different draws to yield the same three coefficients. Binding the table before sampling is essential.

For a field implementation, one option is to draw a monic cubic uniformly and reject if Xᵖ−X shares a factor with it. Every reducible cubic has a linear factor. Every irreducible cubic has three distinct roots among the allowed draws, so this gives the same uniform distribution on cubics. Treat retry limits as possible aborts. Alternatively fix one cubic-field representation and compute the symmetric coefficients from the sampled element. The Lean theorem is existential. Neither a particular random-byte conversion nor an implementation of either sampling algorithm or a Fiat–Shamir reduction is covered.

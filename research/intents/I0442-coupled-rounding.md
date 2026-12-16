---
id: I0442
from: [I0001, I0267, I0268, I0357, I0415, I0417, I0423, I0432, I0435, I0436, O0165, O0167, F0058, F2968, F2969, E03101, E03102, E03103, E03104, E03105, E03107, E03108, E03109, E03110]
keywords: [Akita, coupled rounding, mixed radix, residue tiling, quantization, accuracy tradeoff, virtual digits, linear terminal, word packing]
---

# Can a change of rounding rule save a fractional number of Akita words per result?

A 20-bit residual and a 32-bit residual can both occupy two 16-bit words even if the extra precision is unnecessary. [Scalar interval encodings](I0268-interval-stride.md) carefully bound one quotient at a time. A [different arithmetic procedure](I0432-quality-time.md) can let adjacent results share one ordinary lookup input. Compare at fixed complete prompts and responses, retaining all output positions. Separately measure task quality and the time spent on unaffected operations.

## Joint integer rule

Fix a word size B, positive radices b₀,…,bₙ₋₁ of product B and Dᵢ=B bᵢ. First consider even B and bᵢ. Set Cᵢ=(Dᵢ+B−bᵢ)/2 and Uᵢ=Nᵢ+Cᵢ. Given the signed numerators Nᵢ, define the outputs oᵢ by the following simultaneous requirements.

    Uᵢ = Dᵢ oᵢ + xᵢ + bᵢ xᵢ₊₁,      0 ≤ xⱼ < B for 0 ≤ j ≤ n.

[The integer proof](../Akita/CoupledRounding.lean) works for arbitrary shifted numerators. Starting from zero at the end, evaluate Aᵢ=Uᵢ−bᵢAᵢ₊₁ backwards, reducing modulo B if desired. Set x₀=A₀ mod B. For each successive i take the Euclidean quotient of Uᵢ−xᵢ by Dᵢ for oᵢ and divide the remainder by bᵢ for xᵢ₊₁. The latter division is exact. The invariant xᵢ≡Aᵢ modulo the suffix product proves this, since the product divides B. F3009–F3013 prove existence and uniqueness of the whole path. In particular if the supplied residues are shifted by an integer multiple of D in any coordinate, only the quotient of that coordinate changes.

This is a [finite group factorization](https://www.cs.cmu.edu/~mdinitz/tiling.pdf) with an explicit triangular decoder. Each vector of words produces one vector of numerator residues and conversely. For common b, F3017 counts Bⁿ⁺¹=Dⁿ. At fewer than n+1 words there would be too few codes to recover every independent residue vector from the code alone. This counting statement assumes that decoder and alphabet. It gives no lower bound on PCS work or proofs with other inputs. In particular a restricted set of attainable remainders could have a cheaper encoding.

## Arithmetic accuracy

F3015 gives −Cᵢ ≤ Nᵢ−Dᵢ oᵢ < Cᵢ. Ordinary nearest with ties up is identical precisely on the residual band specified there. Divisible inputs stay exact since Cᵢ<Dᵢ. Away from at most (B−bᵢ)/(2Dᵢ) of a half-integer the answer agrees with nearest. At the boundary keep the half-open convention. The difference in any case is at most one output unit.

| Block n | b | log₂ D | Maximum absolute error in output units | Range words per output | Early words per output |
|---:|---:|---:|---:|---:|---:|
| 1 | 65536 | 32 | 0.5 | 2 | 1 |
| 2 | 256 | 24 | 0.5019455 | 1.5 | 0.5 |
| 4 | 16 | 20 | 0.5312424 | 1.25 | 0.25 |
| 8 | 4 | 18 | 0.6249924 | 1.125 | 0.125 |
| 16 | 2 | 17 | 0.7499924 | 1.0625 | 0.0625 |

A 22-bit and a 26-bit residual also share three words. Smaller divisors dividing Dᵢ can use a common lift by multiplying both numerator and denominator. For a divisor dividing B, independent exact rounding can use one virtual word directly and needs no early digit.

## Distributional prediction

[Lattice noise models](https://www.eng.tau.ac.il/~zamir/papers/lqn.pdf) motivate checking a uniform control. Here the finite bijection makes all digits independent uniform if the block residues are independent uniform. Then eᵢ=Nᵢ−Dᵢoᵢ has mean −1/2 and variance (1+bᵢ²)(B²−1)/12. The covariance of adjacent errors is bᵢ(B²−1)/12. Nonadjacent errors have disjoint digits in this model. For even b and even B/b=2k, one corner below the nearest band has Σⱼ₌₀ᵏ⁻¹ b(k−1/2−j)=bk²/2 digit pairs. Reflection gives the same count above. Thus the theoretical disagreement rate is 1/(4b), about 0.09766% and 1.5625% at n=2 and 4. Empirical weights, integer mass conservation and zero values can all break that premise. The numbers predict neither a top-token disagreement rate nor accuracy on a downstream task.

## Proof boundary

Use the [output projection](I0436-virtual-mass.md) as a test case with B=65536. Bind only each block's final digit xₙ−32768 in the early signed Akita source. From xₙ the other xᵢ are virtual affine values Uᵢ−Dᵢoᵢ−bᵢxᵢ₊₁ in the proof field. Test every digit against the same B-element range. F3014 lifts each field equality locally given |Nᵢ|≤2⁶², |oᵢ|≤2²³ and the digit bounds. Never lift a long alternating linear combination. A histogram of counts, even when public, needs the same binding order and independent product checks as the [previous construction](I0436-virtual-mass.md).

At an arbitrary product endpoint let aⱼ be the digit weights. Starting with β₀=a₀, compute βᵢ₊₁=aᵢ₊₁−bᵢβᵢ. F3016 gives

    Σⱼ aⱼ xⱼ = βₙ xₙ + Σᵢ βᵢ(Nᵢ+Cᵢ−Dᵢoᵢ).

Use the first n words per block in their original feature order, separately from the final plane. With independently mixed endpoint challenges for the two planes, the numerator coefficients use only the first point and still factor over time and channel. The last digit gets two separable queries combined before the early opening. Include the centering constant on both and use the true support if a plane contains padding. For n=1 the integer rule recovers the earlier 32-bit quotient. The split product can change costs even there, so time a matched control with the same split.

[Lean checks](../../bench/akita-opening-chain/results/coupled-rounding/axioms.log) cover the stated arithmetic and endpoint identities. A parser, lookup soundness, commitment security, actual accuracy and end-to-end performance remain separate obligations.

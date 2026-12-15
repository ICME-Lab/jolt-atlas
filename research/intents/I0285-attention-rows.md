---
id: I0285
from: [I0001, I0149, I0150, I0166, I0193, I0216, I0231, I0264, I0265, I0266, I0268, I0272, I0274, I0276, I0277, I0283, I0284, F0652, F0690, F0694, F0869, F1573, F1761, F1847, F1874, F1943, F1946, O0111, O0113, E02185, E02186, E02187, E02319, E02320, E02321, E02327, E02328, E02330, E02331, E02333, E02334, E02335, E02336, E02337]
keywords: [quantized attention, private scale, physical keys, column transpose, row projection, rounding, affine terminal, cubic, weighted exponential, Akita]
---

# Can the value and the rounding checks ride on the score proof?

The [48-layer control](../observations/O0111-causal-maverick.md) includes a 23-round score check, a 25-round check on the exponential times its value bracket, a key check and a selected-address check. Across the [recorded intervals](../../bench/akita-opening-chain/results/causal-maverick/all/h100/attention.json) the score check alone took 0.81 s, the value check 7.87 s and the key check 28.41 s. A smaller score inner product becomes more interesting if it removes the need for whole additional checks. Compare two representations of the same projected functional.

## Fixed row equation

Use [one shared stride](I0268-interval-stride.md) with B=65536 and a common channel projection of mass one. On one row let Eⱼ be the rounded exponential, M=Σⱼ Eⱼ, Vⱼ the projected value, o the projected output, k the projected high word, N=Σⱼ Eⱼ Vⱼ. The nine short row fields are t,u,q,d,m,δ,g,j,ε. Write S=δ+g+1 and C=tm+d. Assume the scalar and row lookups, low and high tests and the authenticated bounds of the stride argument. Use A,H,U,T,P as public coefficients of the five projected expressions

    2r = S(2N+M−2Mo−ε) + 2δ − 2Ck
    h = tk+u
    SM+δ−B−Cq
    St−1
    M−ε−2Bj.

Rescale the coefficients for ordinary, undoubled reads. Preserve all direct affine terms of the other row and lookup constraints. These weights become known at the early range endpoint. The primary integer data and multiplicities must have been fixed before that argument. The above weighted sum equals Σⱼ Eⱼ w(Vⱼ)+R, with

    w(V) = S(2A(V−o)+A+U)+P
    R = (2A+U)δ + Hu − UB − T − P(ε+2Bj)
        + S(Tt−Aε) + Htk − C(2Ak+Uq).

Form the product on the Boolean row and channel domains before introducing challenges. The [normal form](I0283-digit-obstruction.md) constrains longer intervals in this family. It makes no assertion that the same table or denominator bound works for every model.

## With committed exponentials

Keep a real residual and E for every causal pair. Restore the omitted high diagonals explicitly, in the tail slots of the existing [mirror](I0149-causal-reads.md). Choose a private maximizing address pᵢ and use the physical key at that reference for the score difference. Use the [original typed graph](I0264-causal-maverick.md), enlarged for the common scalar alphabet if necessary. This requires authenticating each address, its causal bound, the two diagonal payloads, the new table, output lift and count wiring. The reference gap at pᵢ is zero. No winner exchange is necessary.

Now include the head in the row index i, let z(i) denote its physical group and use j for a key. Sum the value-dependent contribution by columns

    U′_{z,j} = Σ_{i:z(i)=z} 2Aᵢ Sᵢ Eᵢⱼ
    Σ_{z,j} V_{z,j} U′_{z,j} + Σᵢ Mᵢ(Sᵢ(Aᵢ(1−2oᵢ)+Uᵢ)+Pᵢ).

All sums use only live pairs. Carry the row-only sum, including R, through a quadratic reduction of the [physical score](I0284-physical-keys.md) and the smaller V inner product. A constant through l binary rounds has endpoint weight 2⁻ˡ. For 40 heads of width 128 at 1024 tokens, start with 20 physical key bits. Keep the 13-bit value sum pending for seven rounds, then include both products with the accumulated scale. At the final point bind K and projected V before fresh checks of those values. The remaining factor of the V product with weights bⱼ and u_z is

    Σᵢ 2 Aᵢ Sᵢ u_{z(i)} Yᵢ,    Yᵢ=Σⱼ bⱼ Eᵢⱼ.

On the score side only a weighted projected Q times the hidden address evaluation remains nonlinear. Combine all these terms in the same row sumcheck as the [bit and causal address tests](I0276-grouped-address.md). For the address term preweight Q on the Boolean rows, then extend that entire linear operand. Ten bits of address and one operand give degree eleven. The rounding expression uses degree at most four, with public weights extended separately. Retain every element of the same projected scalar with its proper sign and scale. Mixing independently false pieces without a prior binding is unsound.

At the terminal bind the address bits and four further linear claims S,o,t and Z=2Ak+Uq using the terminal public A,U. After substitution the only occurrence of C is −(tm+d)Z, affine in m,d. The other remaining evaluations are affine too. Use independent random coefficients on the claimed values and finish in the existing linear trace reduction. A product such as Ak in a claimed Z means the product of the two endpoint values. It is a linear read of k with the now public A. It is not an evaluation of the Boolean product.

Two additional E reads are required, the mass and Y. They have a single coefficient of the form uᵢ+vᵢ bⱼ on each actual pair, even at the high diagonal. For the verifier use the two triangular scans. In a low-key-first producer only the block meeting the mirror boundary in each row requires a partial prefix. This observation does not exempt the prover from reading E. For forming each U′ multiply 2AᵢSᵢ in the field first. In the clipped example per-head absolute products of a centered 32-bit limb with honest E≤4096 sum to at most 2⁵³ over 1024 terms. Recombine limbs and heads in the field. This uses honest data only to choose an exact arithmetic kernel.

## With a deferred exponential

Use one short word per pair and [one optional zero mark](I0277-marked-maximum.md). The gap is the stored offset plus the difference between the diagonal score and that at j. Use the weight w itself in the [column comparison](I0272-column-lookup.md) on both keys of the comparison workload. Carry R in the diagonal of that identity before the column challenge. The mass and the value numerator now require no prior row sumcheck. Use the full multilinear extension of each weight on the paired domain, and enforce its resulting evaluation.

At the fraction endpoint let cᵢⱼ be the projected mask, nᵢ=Σⱼ cᵢⱼ and Yᵢ=Σⱼ cᵢⱼ Vⱼ. This Y is a value scan, unlike the E read in the first case. The weight projection on one row is 2AS Y+n(S(A(1−2o)+U)+P). Suppose γ and ρ are the final known coefficients of the weight projection and R, including pending scales. Store one extra C, honestly encoding C−1 with a signed offset. Use an independent row check with coefficient ξ on C−tm−d. The whole row term becomes three products of affine factors plus an affine remainder

    S [γ(2A Y+n(A(1−2o)+U))+ρ(Tt−Aε)]
    + t [ρHk−ξm]
    + C [ξ−ρ(2Ak+Uq)]
    + γnP + ρ[(2A+U)δ+Hu−UB−T−P(ε+2Bj)] − ξd.

All the brackets can be extended as separate linear operands. Append three products per row to the physical score, using the shifted score coefficient from the marked weight as well. The value scan at the endpoint goes back to V by the earlier suffix transpose. This eliminates the address stage. It needs the late commitment and the full fraction proof. The exact root checks, shifts and interleaving are part of the cost and the soundness argument.

## A local obstruction and size comparison

With no extra C and A nonzero, the two homogeneous cubics in the first row expression are nonzero multiples of S M o and (2Ak+Uq)t m. On free endpoint variables change coordinates to obtain xyz+uvw. To leave an affine function on every fiber of fixed linear observations, each kernel direction must have all pair products zero within both triples. Subtract the second difference at the origin from the second difference at every unit vector to see this in odd characteristic. The quadratic terms cancel. The directions (a,b,a+b,c,d,c+d) then intersect the kernel only at zero. Four observations are necessary under these hypotheses. This says nothing about different equations, precommitted products or a further interactive reduction.

| 40 heads, 1024 positions | Original | Dense without exchange | Deferred |
|---|---:|---:|---:|
| Key-side quadratic product positions including score | 8388608 for score alone | 1048576 + 8192 | 1048576 + 131072 |
| Separate value product positions over pairs | 33554432 | 0 | 0 |
| Live pair words including tail | 41943040 | 41984000 | 20992000 |
| Live words in address or offset plane including tail | 409600 | 819200 | 512000 |

The two word rows overlap on the tail in the new cases. The comparison omits other planes, row stages, earlier ranges, projections on E, lookup product or fraction trees, Akita openings and all witness preparation. Both new choices still handle 20992000 real pairs. Shrinking an inner product does not by itself remove a scan, a commitment or a particular number of seconds.

[F1952–F1963](../Akita/AttentionRows.lean) and the [axiom reports](../../bench/akita-opening-chain/results/attention-rows/axioms.log) cover the projected algebra, both transposes, three-product decomposition, four-observation bound, integer accumulation and stated capacity checks. These are conditional arithmetic results. The comparison does not establish the security or running time of either composed proof.

---
id: I0284
from: [I0001, I0052, I0119, I0144, I0149, I0150, I0193, I0264, I0266, I0276, I0277, F0651, F0691, F0692, F0696, F1847, F1876, F1891, O0111, E02186, E02187, E02327, E02328, E02329, E02330, E02331]
keywords: [grouped query attention, transposed score, physical key, query sharing, bilinear rank, triangular matrix, constant shifts, Akita]
---

# How many scalar products are left after projecting a grouped attention score?

Let H be the number of query heads, G the number of physical key heads, D the channel width, T the number of positions and g the head map. The [causal control](../observations/O0111-causal-maverick.md) has H=40 and G=8. The [Q10 experiment](I0150-shared-attention.md) has H=16 and G=8 per layer. Both use D=128. Their integer procedures and exponential alphabets differ.

## Reverse the reduction

For a query head h and row i take a fixed projected coefficient cₕᵢⱼ on each allowed key j and zero elsewhere. For a reference pₕᵢ set

    mₕᵢ = Σⱼ cₕᵢⱼ
    Aₕᵢⱼ = mₕᵢ [pₕᵢ=j] − cₕᵢⱼ
    U_zjc = Σ_{h:g(h)=z} Σᵢ Aₕᵢⱼ Qₕᵢc.

Here c as a subscript of Q, K or U denotes a channel. Include any row multiplier in the initial coefficients. The projected difference of scores is

    Σₕᵢⱼ cₕᵢⱼ Qₕᵢ·(K_{g(h),pₕᵢ}−K_{g(h),j}) = Σ_zjc K_zjc U_zjc.

The right side uses only GTD products. For the [marked rule](I0277-marked-maximum.md) take pₕᵢ=i. The row offset is an extra linear read. The earlier [rectangular packing](I0149-causal-reads.md) gives two suffixes on weighted Q for every physical column and a diagonal addition. For a secret maximizing reference use a scatter at pₕᵢ in place of the diagonal. Such an address requires subsequent validation.

Perform quadratic sumcheck on the product of the two separate multilinear extensions on the physical domain. Treat any additional fixed linear claim as a pending term scaled by 1/2 per round in odd characteristic. At the endpoint with weights u_z, wⱼ and v_c the U read is

    Σₕᵢ u_{g(h)} (mₕᵢ w_{pₕᵢ} − Σⱼ cₕᵢⱼ wⱼ) Qₕᵢ(v).

The inner sum uses the matching two prefixes and the diagonal. Bind one K scalar, substitute it and combine its own linear check using a fresh coefficient. With the diagonal reference the entire continuation is a linear trace query. With a secret maximizing reference the only remaining nonlinear part is a weighted sum of Qₕᵢ(v) times one evaluation of the chosen address. This order does not duplicate the KV inputs across heads. The prover still needs every contributing Q value and the verifier must compute the actual weights. Multiple head groups, repeated keys and a partial last time interval require consistent masks.

## Conditional optimum

A constant shift of every key of one channel and group cancels. Subtract K_{z,0,c} and omit that coordinate. This gives at most G(T−1)D products of linear forms at a fixed A. For the diagonal reference a causal matrix has diagonal Σ_{j<i} cₕᵢⱼ. Suppose that for each group and i>0 some head in that group has this sum nonzero. This is a condition on the projected coefficients. It can fail at a particular draw.

Set time-zero key entries and all unchosen query rows to zero. The remaining square matrix on G(T−1)D coordinates is triangular by time, with nonzero pivots. Thus the restricted expression has the form xᵀMy with M invertible. If it equals an affine term plus r products of arbitrary mixed linear forms, the pair of factor maps must be injective. In a joint kernel direction the second difference against every test direction vanishes. Vary the second input to obtain x=0 and then vary the first to obtain y=0. The dimension inequality 2r≥2G(T−1)D follows. The argument still works with an arbitrary function of the first input on the original side, by testing the second coordinate first.

This is a lower bound on products of linear forms on independent field inputs, after projection. It leaves open reductions using reachable values, dependencies of Q and K, another reference, different tests or other arithmetic. It does not lower-bound time, storage, parallel depth or the cost of forming the coefficients. Reaching the bound exactly may require extra subtractions and awkward lengths.

| T=1024 | Logical score slots | Physical score slots | Conditional lower bound | Padded physical slots |
|---|---:|---:|---:|---:|
| 40/8 heads | 5242880 | 1048576 | 1047552 | 1048576 |
| 16/8 heads | 2097152 | 1048576 | 1047552 | 1048576 |
| 28 layers of 16/8 | 58720256 | 29360128 | 29331456 | 33554432 |

If three more products per query row remain, carry a separate 2¹⁷-sized term through the first three rounds of the 40/8 example, then extend the two products together. In the combined 28-layer example, 1376256 more terms already fit the unused part of 2²⁵. The [original verifier](../../bench/akita-opening-chain/research/causal-maverick/attention.py) uses 23 score and 25 value rounds. These counts compare different constructions. They are independent of the lookup tree and final PCS costs.

[F1942–F1947](../Akita/PhysicalKeys.lean) prove the transpose, terminal, reference, scans and constant shift. F1948–F1950 prove the pivot, block triangular injection and mixed product lower bound. F1951 and [the axiom report](../../bench/akita-opening-chain/results/physical-keys/axioms.log) check the indicated sizes and foundations. The application must still enforce the reference, score bounds, nonlinear labels, normalization and every projected read.

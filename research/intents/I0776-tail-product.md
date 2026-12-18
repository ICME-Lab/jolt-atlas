---
id: I0776
from: [I0162, I0278, I0342, I0709, I0710, I0711, I0766, I0774, F0813, F2391, F5197, F5235, F5260, F5688, F5690, F5802, F5803, O0416, E05489, E05490, E05492, E05493, E05494]
keywords: [switched tail, deterministic separation, quadratic extension, single product, block incidence, shared offset, Gram window]
---

# Can an incidence test fit inside the score product itself?

For one B-key group put uⱼ=dⱼ−xⱼ−c as in [I0774](I0774-switched-tail.md). Take all of m, c, w and uⱼ in the base field. The errors before projecting anything are

    S = Σ uⱼ(uⱼ−1+m) + 2w − c(c+3)
    I = m(m−1+c).

A fresh scalar combination ordinarily costs a score product and a separate quadratic on m and c. Choosing the weights z(z+1) and 1 splits the latter into (m−zc)(m+(z+1)c). This needs an additional lane and the coefficient comparison has degree two. Look again at [I0709](I0709-paired-scores.md) and [I0710](I0710-reflected-degree.md) before adding that lane.

## Choose the coefficient in the existing extension

Use θ²+4θ=B, B s²=1, with θ outside the base field. Completing the square gives

    vⱼ = uⱼ + (m−1)/2
    D = c − θm/2
    S + θI = Σ(vⱼ−sD)(vⱼ+sD) + (B/2−θ)m − B/4 − 3c + 2w.

The quadratic on m and c is now a single negative square shared by the entire block. Cancellation of two nonzero errors is impossible at a Boolean block since 1 and θ are linearly independent over the base. No further challenge is used to combine the two local identities. Randomly projecting the blocks and reducing the products still carry their own costs and soundness losses. No such deterministic separation is implied for two arbitrary extension-valued errors. Require fixed base-field entries before the first projection. The sparse record address must select the same physical fiber for both components.

## Concrete forms

In the [wire basis](I0766-three-products.md) U²=2 over p=2⁶⁴−59. Let λ=3789919121787743779 so λ²=6. Denote a wire by its two coordinates.

* For eight keys use θ=−2+λU, V=4u+2(m−1), Q=U(c+m)−λm. Add (16(2w−3c+6m−2),−16λm) to the sum of (V−Q)(V+Q). The answer is (16(S−2I),16λI).
* For four keys use θ=−2+2U, V=2u+m−1, Q=c+m−Um. Add (4(2w−3c+4m−1),−8m) to the same product sum. The answer is (4(S−2I),8I).

The two linear corrections can be supplied by the same c, w and m reads as the rest of the test. Price these reads. The products differ in their constant offsets only. On the [low-key window](I0162-energy-window.md), the slope of both factors is the same scaled difference of rows of u. The offsets cancel even on an invalid witness, provided the data are blockwise constant. Only one low-key projection of the submitted gaps remains. Reuse that point for QK and the address reads. Include all shape, padding, range and terminal authentication costs before comparing with the ordinary gap product.

## First messages

The [checked reduction](../Akita/TailProduct.lean) applies directly to the valid record fiber. For adjacent values a,b of V with the same Q, the product after interpolation at r obeys

    2F(r)=F(0)+F(1)+(2r−1)(b²−a²)+2r(r−1)(b−a)².

The incoming claim supplies the first two terms as a sum. Repeated use therefore needs just the Gram of V for the low-axis messages. Every V on an honest eight-lane block has absolute value at most 227678. It is zero on a hit. Subtracting the fixed hit value from Q makes both factors zero there, with an affine correction to the block claim. The identities hold on arbitrary data. Skipping work in the honest prover must never become a verifier assumption. A full implementation must still enforce the common sparse scatter, the anchor and the high-axis interpolation.

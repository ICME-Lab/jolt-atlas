---
id: I0359
from: [I0001, I0070, I0073, I0075, I0081, I0149, I0154, I0167, I0211, I0249, I0254, I0256, I0266, I0280, I0289, I0351, I0358, F0115, F0116, F0117, F0118, F0154, F0171, F0173, F0175, F2003, F2482, E02643, E02645, E02646, E02647]
keywords: [signed bit, difference of squares, matched products, Booleanity, reflected address, equality weight, Akita, simultaneous projection]
---

# Can four signed bits and two products share a single gate?

[The obstruction on three values](I0358-affine-copies.md) uses pure second differences. On a two-symbol alphabet every square has an affine expression. In particular use the [virtual sign](I0075-half-sign.md) S=2b−1 even if the actual Akita coefficient stores −b. The target S²=1 enforces Booleanity in odd characteristic. Do not assume this relation for received data.

Suppose 2ᵈ rows each carry four field values x,y,u,v. Check all of their squares against public expectations as well as a prescribed value

    T = Σᵢ (xᵢ yᵢ + uᵢ vᵢ).

For weights a,b on the two products scale y by a and v by b, changing their square targets to a² and b². They may vary by row but must be fixed before the draw. Each sign requiring a test needs at least one nonzero scale. To test a sign independently, pair it with a public zero with expected square zero. Pure sign checking may instead bind one free T before the draw. Reusing values is valid only if their occurrences are linked to the same original data.

## A common scalar multiplying both products

Use n=d+2 fresh field coordinates r and equality weights χᵣ. Write bar for bitwise complement over the indicated width. Assign the four slots the addresses

    X=(00,i),   Y=(11,bar i),   U=(10,i),   V=(01,bar i).

This is a bijection. At every address z, χᵣ(z)χᵣ(bar z)=K=∏ⱼ rⱼ(1−rⱼ). Calculate on the original Boolean rows

    Aᵢ = χᵣ(X)xᵢ + χᵣ(Y)yᵢ
    Bᵢ = χᵣ(U)uᵢ − χᵣ(V)vᵢ
    Gᵢ = (Aᵢ+Bᵢ)(Aᵢ−Bᵢ).

Check Σ Gᵢ against 2KT plus the sum of squared equality weights times the expected squares, with positive signs at X,Y and negative at U,V. This public correction factors for unit signs. Arbitrary weights may require work linear in their support.

Let e(z) be the signed difference of the actual and expected square. The discrepancy for every field assignment is

    Σ_z χᵣ(z)² e(z) + 2 K [Σᵢ (xᵢ yᵢ+uᵢ vᵢ) − T].

At a Boolean r all except that address vanish, including K. If every square is correct, setting every rⱼ to 2 detects any remaining scalar error. The total degree is at most 2n. With uniform independent draws from a field of size q, the error is at most 2n/q for either kind of failure. Zero factors require no special case. The graph includes the [slot bijection, gate identity, sign equivalence and fixed-input risk](../Akita/SignProducts.lean) and [axiom checks](../../bench/akita-opening-chain/results/sign-products/axioms.log).

## Where the remaining work goes

For unsigned bits 4bc=(2b−1)(2c−1)+(2b−1)+(2c−1)+1. Bind the resulting scalar sign target and check the affine difference to the prescribed unsigned target, or carry that affine term through the subsequent reduction. Other examples include a binary count leaf after [contracting copies](I0358-affine-copies.md), with its specific affine terms, and a matched selection of products among one-hot indicators. For an already supplied random dummy proof, explicit bitness can be redundant. Compare against its actual scalar leaf cost before choosing this layout.

The number of variable products is one per four slots in the projected gate. The prover still forms two weighted operands, reduces their product and authenticates the resulting linear forms. A last sumcheck weight at i multiplies χᵣ(i) on one half and χᵣ(bar i) on the other. Even the unit-scale case can leave two physical points or a further [linear batching round](I0254-packed-trace.md). A measured win needs the physical reads, public weights, early signed layout, first-pass arithmetic and verifier all priced. Neither a faster proof nor any cryptographic change to Akita follows from this gate count.

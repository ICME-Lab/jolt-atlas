---
id: I0381
from: [I0001, I0021, I0043, I0119, I0296, I0298, I0300, I0312, I0361, I0380, F0180, F2071, F2105, F2603, F2604, E02726, E02727, E02728, E02731]
keywords: [tensor product, packed matrix multiplication, coefficient basis, one-hot inputs, negacyclic convolution, distinct axes]
---

# Can two packed operands cover a complete matrix product without wasting input lanes?

Take the [panel extraction](I0380-panel-product.md) over two commutative algebras A and C over a field K. Fix bases e and f of sizes s and t. Let Z=A ⊗ₖ C, with commuting actions on distinct factors. In the intended negacyclic instance these bases are the coefficient positions of separate words. Even if A and C are isomorphic, keep the two actions separate.

For each output block i put weights wᵢₖ in A for each input feature k. For each token block j put inputs vⱼₖ in C and outputs oⱼᵢₗ in C, with l a physical output row within block i. Let yⱼ=(vⱼ,oⱼ). Choose

    P(wᵢ)(yⱼ) = Σₖ wᵢₖ ⊗ vⱼₖ,     Gᵢ(yⱼ) = Σₗ eₗ ⊗ oⱼᵢₗ.

Both are C-linear in the token panel and P is A-linear in its first argument. In the tensor basis the equality at coordinate (l,r) is exactly

    Σₖ [wᵢₖ]ₗ [vⱼₖ]ᵣ = [oⱼᵢₗ]ᵣ.

This is an equivalence over K, including the entries of all partially occupied panels. A one-hot example explains the use of two actions. In a single ring the products of two distinct basis vectors in opposite orders coincide although their outer products differ. Low bit width by itself does not remove the lost equation.

## Shape

For divisible heights n and m and inner width h, the two sources carry nh and (h+n)m scalar positions. Their decoded responses have sh and t(h+n) positions. The tensor terminal has st positions regardless of the number of complete panels. An explicit test still computes hst scalar products in P and applies the public action to the output. For nondivisible dimensions a simple complete-tile layout rounds n up to a multiple of s and m to a multiple of t. All counts precede digitization and inner-map layout. The tensor is a derived value and need never be an Akita source if its evaluation can be reduced after the responses have been bound.

[The packed application proof](../Akita/PanelTensor.lean) checks F2605–F2610. [The axiom report](../../bench/akita-opening-chain/results/panel-tensor/axioms.log) concerns the algebraic statement. This does not connect untrusted integers to the field, prove a norm bound, or specify an opening for the derived test.

---
id: I0376
from: [I0001, I0010, I0011, I0013, I0020, I0038, I0039, I0048, I0266, I0296, I0361, I0362, F0005, F0006, F2503, F2504, F2506, F2510, O0111, O0130, E02654, E02716, E02717, E02718]
keywords: [Akita Fold, bilinear form, sequential challenges, Gram matrix, quadratic relation, tensor product, low-bit response]
---

# What changes if the quadratic Fold has two challenge axes?

The [short-code comparison](../observations/O0130-spectrum-screen.md) shows how the commitment input and the successor witness can move in opposite directions. Return to the algebra of the successor. Can one recomposed Akita response serve an application relation without storing the [simultaneous mixed matrix](I0362-quadratic-state.md)? This changes the protocol of [Akita Fold](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/akita-fold.md). [LaBRADOR §5](https://eprint.iacr.org/2022/1341.pdf#page=13) already treats amortization with mixed terms.

## Sequential messages

Take an m by n array xᵢⱼ of blocks over a common commutative challenge ring R. Assume an R-linear H, a bilinear form B to R, fixed images eᵢⱼ and fixed diagonal targets qᵢⱼ. The opening projections and inner images must use the very same H for all blocks. Require Hxᵢⱼ=eᵢⱼ and B(xᵢⱼ,xᵢⱼ)=qᵢⱼ for each block. With a nonsymmetric B the two sides may be different panels.

1. Bind, for each column j and i<k, the mixed entry B(xᵢⱼ,xₖⱼ)+B(xₖⱼ,xᵢⱼ). Construct upper triangular Gⱼ with these entries and the prescribed qᵢⱼ on the diagonal.
2. Draw a of length m. For yⱼ=Σᵢ aᵢ xᵢⱼ the verifier already has the image Σᵢ aᵢeᵢⱼ and diagonal claim dⱼ=aᵀGⱼa. Bind a second upper triangle L using these dⱼ and mixed terms of the yⱼ.
3. Draw b of length n. Keep one z=Σⱼ bⱼyⱼ. The new relation checks H z=Σⱼ bⱼΣᵢ aᵢeᵢⱼ and B(z,z)=bᵀL b. Require the appropriate shortness of the actual response.

For every fixed matrix the leading coefficient on a coordinate line is its diagonal. No symmetry, division by two or honest off-diagonal assumption is needed for this property. The two mixed lists contain n binom(m,2)+binom(n,2) ring elements. At fixed K=mn the balance is near m=(2K)^(1/3), with O(K^(4/3)) entries. The later list depends on a. The simultaneous lower bound for arbitrary challenges does not apply to this message order.

## Another projection

After binding e and q, draw independent column weights θ. Send just the mixed entries of Σⱼ θⱼGⱼ. After a, bind all dⱼ and check their θ-weighted sum against the first matrix. Continue with L as above. There are binom(m,2)+n+binom(n,2) entries, linear in K for a nearly square array. The weaker first test will require a consistency argument between different choices of θ. Computing mixed values by the obvious pair loops still costs n binom(m,2) terms in the first stage.

For orientation, 423 polynomials with two blocks apiece give K=846. The simultaneous count would be 357,435. A 9 by 94 order uses 7,755. The weighted version uses 1,252 for 47 by 18, or 871 with 24 zeros in 29 by 30. The counts apply to one R-valued bilinear form. The observed 423-polynomial trace does not perform this test.

## Conditions still to establish

Honest z uses products of short symbols, potentially increasing the Fold digit width. In extraction the second-stage divided differences have separate denominators at different a. [Akita §3.8](https://opencryptology.org/2026/1983/text) distinguishes nested and flat sibling families. [Maltese §1](https://opencryptology.org/2026/2067/text) discusses norm growth in iterated small-challenge folding. A new consistency argument, a concrete collision budget and an application relation worth this cost are all needed. A general coordinatewise product is not automatically bilinear for the challenge-ring action. No assertion here converts a weak response into a bounded digit or certifies the entire proof.

See [F2581–F2587](../Akita/NestedGram.lean) and the [axiom inspection](../../bench/akita-opening-chain/results/nested-gram/axioms.log).

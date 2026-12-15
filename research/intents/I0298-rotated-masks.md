---
id: I0298
from: [I0001, I0010, I0011, I0012, I0023, I0039, I0040, I0103, I0236, I0253, I0266, I0296, I0297, F0006, F0007, F0009, F0010, F0288, F2071, F2075, F2083, E02418, E02420, E02422]
keywords: [scalar projection, pre-challenge state, equality polynomial, response rank, negacyclic convolution, coefficient extraction, row projection]
---

# Does requesting only a scalar avoid retaining the orbit?

For an n by m integer matrix W, put a output rows and b input positions in each ring, ab=S. Leave a full ring partial for each of n/a output blocks, after contracting m/b remaining column coordinates at the common point. A short selector per block projects the sources to S(m/b) values per digit. Thus the two logical sizes are

    bound partials = nb,          projected source = am,
    product = Snm.

They move in opposite directions. This identity holds for this layout before padding. It does not establish a universal lower bound. Transposing the product can help when [a first contraction](I0253-early-inputs.md) is already available. But can we retain less of that contraction if only one scalar is used in the final proof?

## Recovering a row from a scalar oracle

Let R have basis 1,U,…,U^(S−1) over F with U^S=−1. Write [ ]₀ for the constant coefficient. Let the unknown rows be xᵢ∈R. Fix a mask z before the selectors c. Suppose the only state available must support the exact read

    [ z Σᵢ cᵢ xᵢ ]₀

for every legal selector tuple. For each i and t require two choices differing only at i and by 2U^(S−t) there. The full weight-31 alphabet on 128 positions permits this by fixing a support containing the desired position and changing its sign. For t=0 reverse the order of the two signs.

The difference of the returned scalars is −2 times coefficient t of z xᵢ. When 2 is invertible this recovers every coefficient. A unit z then recovers xᵢ. This works on an arbitrary subset of possible inputs. Over a finite field with unrestricted rows, the number of possible states is at least |F|^(S·number of rows). Exact nonlinear compression cannot evade the count. A zero mask would of course give a constant answer. The fork argument requires the sign pairs, not merely many possible challenges.

## Why the ordinary equality mask meets the premise

For S a power of two, multiply the factors

    (1−rⱼ) + rⱼ U^(−2ʲ)       for 0≤j<log₂ S.

The mask reads the multilinear equality weights by the constant term. The inverse powers pair with positive powers in the input. Put V=U^(−2ʲ) and m=S/2ʲ. Then V^m=−1. When r=0 the factor is one. Otherwise it equals r(V−t) with t=(r−1)/r and so is a unit whenever t^m≠−1. In fact V−t divides V^m−t^m. The map from nonzero r to t is injective.

In the extension field of size Q=(2⁶⁴−59)², Q−1 is eight times an odd integer. No eighth power is −1. Only m=2 and m=4 can yield exceptional factors. There are at most two and four exceptional inputs respectively. Marginally uniform coordinates therefore give a nonunit probability at most 6/Q, without requiring independence. If the model or point is fixed, test the factors directly. No probability over a verifier-chosen point is necessary in the deterministic statement.

## What this rules out

[The formal results F2086–F2094](../Akita/RotatedMasks.lean) and [axiom checks](../../bench/akita-opening-chain/results/rotated-masks/axioms.log) extend the [full-response observation](I0012-fold-state.md) to this scalar read. They do not rule out communicating only a scalar while keeping the complete state elsewhere. They also do not require arbitrary field rows to occur in a fixed quantized network. Access to a model, another committed table or new interaction can supply the information. A single scalar equation alone does not inherit the collision estimate for a full ring equation in [I0296](I0296-orbit-projection.md).

---
id: I0279
from: [I0001, I0073, I0106, I0239, I0246, I0254, I0258, I0266, I0269, F0136, F1671, F1674, F1768, F1772, O0112, E02187, E02288, E02289, E02290, E02291, E02292, E02293, E02294, E02295, E02296, E02297, E02298, E02299]
keywords: [Akita, expert routing, one hot, simultaneous diagonalization, polarization, tensor rank, subcube, common point, sumcheck]
---

# How few short roles suffice if each packed block contributes only its own square?

[The address construction](I0269-address-banks.md) can continue a short list of products directly into Akita. It needs a compatible arrangement of short projections and large planes. In the [128-expert example](I0258-router-ranges.md) the earlier layout reads seven bits and five 128-wide blocks at distinct coordinates. One issue is their interaction with the larger input and down-product tables. Another is whether the nonlinear checks themselves require multiple physical polynomials. Separate those issues.

## Move the expert index into the last seven low feature coordinates

Use a 128-vector Y of bits at every time, with unit mass. The selected row w is its only one. The first-index correction for expert j is Lⱼ=Σ_{a>j} Yₐ. A projected read with weights fⱼ gives coefficient Σ_{j<a} fⱼ on Yₐ. The model selection coefficient at a fixed earlier expert point q is E(t)=Σⱼ eq(q,j)Yⱼ(t). On Boolean times this equals the original address lookup.

Process the ten time coordinates first on all terms multiplying E, then seven low feature coordinates and three high ones. At the time point bind one E value and put a new random coefficient on its linear check in the feature sum. The selector coefficients commute with the time contraction by F1897. Require fresh binding of the one claimed E before any feature draw. A pointwise product of a time weight, E and two data operands has degree four, compared with ten for seven address bits and the same other factors. The remaining local terms must respect this degree. After substituting E the feature degree for a multilinear weight and two data operands is three.

Distinct additive terms may use the same coordinate sequence with different physical orders if every nonlinear term and every repeated role respects its ordering. Linear terms admit a change of order by applying the transpose to the public weights. Changing the order changes the messages, costs and hash commitments. The previous CPU replay of the 294 projections does not validate these changes.

## A single short plane

Use y for the preclamp quotient, k for its clipped value, u=y−k, d=|u| and s=8k+l for the final score with 0≤l<8. Then the raw word is W=8u+s. Keep the original eight range reads, with the last using v−s−L for the disclosed winner v. Store the seven signed roles Y,s,s+Y,y,k,u,d, one in each of seven 128-wide blocks. Authenticate the two linear copies u=y−k and t=s+Y. In odd characteristic the products have the representation

    2Ys = t² − s² − Y²
    2ku = y² − k² − u².

All four nonlinear tests Y²−Y, Y(v−s), d²−u² and 2047d−ku now use only affine terms and individual squares. Apply a multilinear selector for the current block and use the full polynomial at the high coordinates in each summand. The Boolean sum recovers the original expressions. The high endpoint is a single ordinary plane read. All equalities on original entries must be bound before taking random combinations. A square of an interpolated sum is used only in the chosen extension of that square. No equality with a product of distinct off-cube evaluations follows automatically.

## A dimension bound on this representation

Assume the layout fixes m linear forms over an odd field before the random combination. Assume the separate homogeneous quadratic parts are represented identically on all five inputs. Two combinations of their squares must supply

    A = 2Ys + 2uk + d² − u²
    B = Y² + d² − u².

For their polarized forms let j map (s,k) into those two coordinates and let J map them to (Y,u)=(s,−k), zero elsewhere. Then A is nonsingular, B(jx,−)=0 and B(Jx,−)=A(jx,−). The [two-slice literature](https://arxiv.org/pdf/0808.1167#page=7) includes the general invariant-factor lower bound in Theorem 3.5. Here the two length-two chains at zero give a direct proof over the application field.

Write L for the map into the m fixed coordinates and a,b for the diagonal weights. Put f(k)=b·L(jk), g(k)=a·L(jk)−b·L(Jk) with pointwise multiplication. Map (x,k) to the coset of a·L(x)+g(k) modulo the image of f and the value f(k). In the kernel, pairing the first component with every L(y) forces x=0. Since f(k)=0, a·L(jk) vanishes wherever b is nonzero. But g(k) belongs to the image of f, so a·L(jk) vanishes also where b is zero. Nonsingularity forces jk=0, hence k=0. The target has dimension m. Thus m≥5+2=7.

[F1891–F1897](../Akita/DiagonalRouter.lean) prove the injection and its application, the square identities, signed capacity, prefix and selector contraction. The [axiom checks](../../bench/akita-opening-chain/results/diagonal-router/axioms.log) concern these claims. The lower bound allows a change of basis but fixes the identities. Replacing the identities with equivalent integer conditions on the supported inputs changes the question. One occupied 1024-wide plane also need not remove a physical polynomial if other packing constraints leave a hole.

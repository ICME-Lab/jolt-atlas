---
id: I0155
from: [I0001, I0081, I0099, I0130, I0131, I0139, I0140, I0147, I0148, I0150, I0151, I0154, F0172, F0175, F0256, F0435, F0534, F0609, F0612, F0617, F0620, F0622, F0683, O0008, O0015]
keywords: [tied embeddings, token lookup, initial residual, tagged projection, sumcheck, adaptive scalar, zero padding, proof communication]
---

# Can a single projection bind the first residual state to the input tokens?

[O0008](../observations/O0008-residual-tradeoff.md) identified a second, linear cost after removing public QKV. At 1,024 positions the input embeddings still take 2,097,152 bytes, even when the verifier already checks commitments to the first state and to the tied vocabulary matrix. [O0015](../observations/O0015-interval-transport.md) gives the same-codec control. The question also concerns the work of reading this table at the verifier.

## Use the existing embedding equation

[FlashProve §11.2](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-2-feed-forward-segment.md#L865-L868) combines repeated token IDs into a vocabulary selector. [Group 12](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-2-feed-forward-segment.md#L953-L955) equates an evaluation of the first stream with the same embedding claim. [Sable §6.5](https://arxiv.org/pdf/2611.14083#page=20) also reduces the first residual read to an embedding claim using public IDs. Use this relation with the two Akita commitments and [F0435](../Akita/WeightBasis.lean) for repeated IDs. The quantization, hiding and the linkage of the embedding matrix to the head differ. Keep the [existing row-first schedule](I0099-row-first.md) for the tied weights and [the existing residual sumcheck](I0147-residual-product.md) for the state.

Let X be the first state at its padded height N, W the registered vocabulary matrix and tok the public input sequence of length T. The reference row is Yᵢ=W[tokᵢ] for i<T and zero for i≥T. Draw the existing ten channel coordinates and one independent tag uᵢ per position, including padding, after binding both tables. Write h for the channel equality weights. Send one field element

    v = Σᵢⱼ uᵢ hⱼ Xᵢⱼ.

Do this before drawing the first row challenge. Use v as the incoming claim of the row-first check, whose weight side visits only real tokens. Its selector adds the tags of repeated IDs. This retains all partial sums and the row challenges shared with the other matrix checks. No model vector is sent or opened at an extra point.

## Bind the other side independently

The second reduction absorbs the complete first reduction including v. Charge v to the initial X plane in its aggregate sumcheck, using a fresh independent coefficient η. For the first stage its right-hand side adds ηv and its integrand adds ηuᵢhⱼXᵢⱼ. This term is separable and linear in X. It fits the existing quadratic channel and cubic time degrees. Authenticate X at the same terminal point as the existing 171 polynomials. Leave all range products, high-part restrictions and norm claims intact. Padding tags are necessary because the previous verifier compared the opening with a zero-extended public table. The old comparison cannot simply disappear.

## The scalar can depend on the challenges

For fixed X and Y, the discrepancy v−⟨u⊗h,X⟩ is chosen after u and h. If it vanishes, reuse the nonlinear continuation of [I0140](I0140-entry.md). A false fixed input table first pays at most 11/q for a zero tagged difference, then (20+1+217)/q for the conditioned branch. If the discrepancy is nonzero, condition on all other work up to the independent residual coefficient. The fresh coefficient, ten quadratic rounds and at most ten cubic rounds contribute (1+20+30)/q. For each fixed first draw use the larger conditional bound. Check this with the original adaptive transcript lemmas, without conditioning on successful opening verification. Treat correct terminal equations as hypotheses. Account separately for the other checks, binding, extraction and noninteractive security.

## Cost and scope

For ordinary greedy checks this should remove 2TK bytes, add 16 bytes and remove two dense verifier reads while keeping a prover read. Count the actual openings separately. Keep the same repeated tokens, predictions, quantization and model. Use the public-embedding path as a control. The [representative cover](I0131-head-cover.md) also needs individual input rows for exact scores, so test its original path separately.

## Conditional theorem

[EmbeddingLink.lean](../Akita/EmbeddingLink.lean) composes the tagged read and the existing adaptive transcript. F0746 gives 51 units after a false scalar. F0749 splits the two branches pointwise. F0751 applies the 249-unit result to any two unequal fixed input tables with the same transmitted scalar. The two terminal equations in the hypothesis are against the true committed evaluations. They include the contribution of the scalar in each initial claim. The state-side discrepancy is measured against both live and padded rows. The result does not add a security claim for the other arithmetic checks, commitments, opening protocol or Fiat–Shamir transform.

## Result

[O0019](../observations/O0019-embedding-transport.md) compares seven complete requests and the previous public input path. The linked scalar removed the dense input without adding a terminal opening. Net transport savings depend on the codec and the new lengths of the existing openings. The exact-score representative cover still uses the public input.

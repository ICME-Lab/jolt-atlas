---
id: I0149
from: [I0001, I0080, I0109, I0110, I0144, I0145, I0147, I0148, F0328, F0329, F0647, F0651, O0001, O0004, O0008, O0011, O0012, O0013]
keywords: [causal attention, paired rows, triangular packing, maximum gather, prefix sums, adjoint read, grouped-query attention, qa, shared commitment]
---

# Can the maximum, gap and value checks read a common committed attention table without sending Q, K or V?

The [surviving Q10 layer](../observations/O0013-s13-layer.md) proves the right relation but its selector count is high. [The full-request comparison](../observations/O0008-residual-tradeoff.md) avoids much of that storage by having the verifier recompute attention. Aim to keep the former's tensor identities and the latter's batched weight check. The two readers may have [independent coefficients](../observations/O0011-two-readers.md).

## Provenance and assumptions

- [FlashProve §11.3](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-3-attention-segment.md#L304-L349) uses an attained maximum, the shared qa of §11.2, paired tile rows and separate diagonal tiles. [Sable §§6.3–6.4](https://arxiv.org/pdf/2611.14083#page=19) uses an authenticated gather and triangular tiling. The [earlier Qwen implementation](../../bench/akita-opening-chain/src/segment/scores.rs) uses a disjoint dyadic cover and [a committed winner](../../bench/akita-opening-chain/src/segment/maximum.rs). Those hidden-index checks remain relevant for privacy.
- Row pairing is also used for [balancing causal attention](https://scalable-ai.eecs.berkeley.edu/F2026/assets/lecture_slides/lecture6.pdf#page=14). [Rectangular full packed storage](https://www2.imm.dtu.dk/pubdb/edoc/imm5156.pdf#page=3) predates these proofs. Here the question is which indexing preserves simple factors for a verifier query when Q and K are committed in Akita. [I0109](I0109-scores.md) already discusses prefix sums, relative keys and the adjoint read for a fixed reference.
- Work in the clear. Give one public index pᵢ≤i per row, fixed before the first challenge. It can depend on the query row. Validated nonnegative gaps against all allowed keys then force an attained maximum by [F0647](../Akita/Quotient.lean), including ties. This saves a private gather check at the cost of revealing the positions. Reuse the Q10 function and [its actual coefficient ranges](../observations/O0012-qa-range.md).
- Preserve the two rounding steps, the embedding and response binding and the causal mask. The input to the output projection must be the same rounded o authenticated here, evaluated at the point used by the model. A standalone head test with its own output challenge is insufficient.

## Mirror both axes

For T=2m use a rectangle with 0≤r<m and 0≤s<T. Write bar(i)=T−1−i. Map s≤r to (r,s) and s>r to (bar(r),bar(s)). Store the m remaining high diagonal entries (bar(r),bar(r)) in a tail. For power-of-two T both pieces have power-of-two size. We need to check bijectivity, including all diagonal cells. The rectangular folding uses the same row pairing as the public specification but reverses the key coordinate within the second row. In particular the key index in that row is independent of the row index. There are no future entries in this encoding.

A query with rectangle weights aᵣ bₛ and tail weights dᵣ has the following coefficients on original positions.

    Cᵢⱼ = aᵢ bⱼ                          for i<m and j≤i
         = a_bar(i) b_bar(j)              for i≥m and j<i
         = d_bar(i)                       for i≥m and j=i
         = 0                              otherwise

Write Rᵢ=Σⱼ Cᵢⱼ and Bᵢⱼ=Rᵢ [pᵢ=j]−Cᵢⱼ. Then the contracted score gap is Σᵢ,c Qᵢc (BK)ᵢc. A quadratic sumcheck leaves an evaluation of Q and a linear read of K with row weights Bᵀu and channel weights v. The latter is a scatter to pᵢ of uᵢRᵢ, minus Cᵀu. Obtain Cᵀu by suffix sums on the two row ranges and the separate diagonal. A weighted read of values in the numerator uses the same Cᵀ on the value coefficients without the scatter. Aggregate queries sharing a KV head before the final opening.

The verifier should require linear work in T per head to compute the public coefficient vectors. The prover still forms the original pairs. Count padding, independent openings, any extra reads and publicly disclosed indices before drawing conclusions about the full system.

## Result

[F0687–F0697](../Akita/Readback.lean) cover the packed causal reads. [The shared group](I0150-shared-attention.md) then uses an attained maximum to eliminate the high diagonal tail. Its [coefficient test](../../bench/akita-opening-chain/research/qwen-fold/qa_reads.rs) compares dense and factored products with repeated positions, including padded heights 64, 256 and 1,024. The weights use both coordinates of the extension field.

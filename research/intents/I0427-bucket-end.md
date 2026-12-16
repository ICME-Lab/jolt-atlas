---
id: I0427
from: [I0001, I0323, I0327, I0339, I0340, I0425, I0426, F2290, F2309, F2310, F2379, F2903, O0128, O0153, E02969, E02971, E02973, E02975]
keywords: [alphabet search, padding boundary, sparse position, maximum class, exact tie, heterogeneous shift, Akita]
---

# How large should the late table be once the integer inference is fixed?

A single occurrence scan can retain a small set of statistics for the exact [shifted protocol](I0327-direct-gaps.md). Fix a request with N live gaps Dᵢ. The first permanently zero label Tᵢ may vary as in [the typed construction](I0426-unit-columns.md). The window B is a representation choice made before random tests. Choosing its size cannot change the integer outputs.

## Which candidates matter?

For B>max Tᵢ set

    jᵢ(B) = floor(max(0,Dᵢ−Tᵢ)/(B−Tᵢ))
    k(B)  = #{i with Dᵢ ≥ B}
    J(B)  = maxᵢ jᵢ(B)
    m(B)  = ceil(k(B) (a + clog₂ J(B))/8).

Use zero for the maximum over the empty set and for clog₂ 0. Each marked position takes a bits, usually clog₂ N. Each class starts at one, so transmit j−1. Fixed headers cover B, k, J. Hold all other charges independent of B apart from the number of late polynomials. For U alphabet entries per polynomial and P bytes per polynomial, minimize

    P ceil(B/U) + m(B).

F2904–F2908 show that rounding B upward to the next multiple of U weakly improves this price. The support shrinks, every rank decreases weakly, and the polynomial count is unchanged. Stop at the first valid endpoint above all gaps. In the [signed layout](I0340-window-cost.md) use U=131072 and P=2097152. For each legal early width compare only the endpoints. If a field, table or header limit cuts a bucket short, use its last legal candidate. A table exceeding the last zero onset is required only for this particular displacement rule. Other representations can have different constraints.

## Ties and the unpadded count

Suppose C is a full bucket endpoint and a≥8. For B≤C in that bucket, tying its body m(C) requires exactly the same marked positions (F2909–F2910). If k(C)=0 take the least valid B above every Dᵢ. Otherwise set

    M = 2^(floor(8m(C)/k(C))−a).

F2911–F2913 show that the tie is equivalent to both inequalities

    B ≥ 1 + max of Dᵢ over Dᵢ<C
    B ≥ 1 + maxᵢ (Tᵢ + floor(max(0,Dᵢ−Tᵢ)/(M+1))).

Ignore an empty bound. Respect the bucket's lower end and the integer-lift checks. For the second test the maximum gap per type suffices. For the first keep the largest gap strictly under C. The result accounts for unused bits in the last byte. For example one exceptional position at a=26 and J=2 leaves five unused bits, so any new J through 64 still costs four bytes for that one entry. A change in class can leave the size fixed.

For an exact padded search the only empirical summaries needed at each endpoint are the marked count and the largest gap per type. Store the largest unmarked gap as well for the exact raw tie. Neither the prover's summaries nor its choice of B are trusted. Bind and check the sorted positions, ranges, masks and displacements under the public limits. The verifier needs to check the proof for the submitted window. Optimal selection by the prover is optional.

## Limits

This price includes the public list in the data produced. The full alphabet and the padded commitment can differ substantially. This argument does not price a secret list, occurrence computation, challenge rounds, physical terminal, verifier operations, processor time or peak memory. A variable body can also disclose information about the request. The monotone scan need not apply to a compressed data-dependent list, to nonmonotone catalog payloads or to choosing a different integer model per request.

See [Lean](../Akita/BucketEnd.lean) and the [axiom check](../../bench/akita-opening-chain/results/bucket-end/axioms.log).

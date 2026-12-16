---
id: I0357
from: [I0001, I0144, I0150, I0183, I0216, I0254, I0256, I0264, I0266, I0268, I0289, I0337, I0340, I0345, I0346, I0347, I0348, I0349, I0353, I0354, I0355, I0356, F1723, F1755, F2430, F2436, F2462, F2466, F2472, F2477, O0110, O0111, O0128, E02618, E02634, E02636, E02637]
keywords: [cost frontier, rounded attention, scalar products, fractions, sparse multiplicities, quantized values, signed Akita catalog, early and late data]
---

# Which rounding strategy survives the cost of its table?

Compare a population of R rows with C=128 outputs each. Let N=RC. Assume that the same dictionary, reductions and authenticated trace could serve the population together, subject to [independent acceptance](I0337-shared-histogram.md). A large joint batch is a conditional calculation. It need not have the same transcript as one proof per request or the measured [layer control](../observations/O0111-causal-maverick.md).

## Quantities

Use a common signed 16-bit Akita word. Count every logical word in a committed early source and every later challenge-dependent word separately. Include the full range of honest counts. In these examples two words cover the honest 32-bit counts. Eight words encode an extension value. For a physical comparison, independently round each commitment stage up to a multiple of 2²⁰ words and use the signed planner at that width. Do not fit unrelated late data into early padding. The planner rows are isolated commitments at one common query each. Simultaneous authentication of several terminal reads still needs an appropriate reduction.

| Layout | Live work | Early words | Later words |
|---|---|---:|---:|
| [Channel control](I0264-causal-maverick.md) | 4N scalar | 2N | none charged |
| [Interval stride](I0268-interval-stride.md) | 2N+8R scalar | N+9R | none charged |
| [Power](I0346-power-lookup.md) | N+2R weighted, one row product per row | R+2Z | 8Z then 8W |
| Unit fractions | n unit fractions | flags+2M | 0 |
| [Radix](I0353-radix-product.md) | n scalar | flags+gM | 0 |
| [Fixed list](I0355-anchor-product.md) | n+3L scalar | flags+gM+2L+b+address counts | 0 |

Here Z is a public table size covering all denominators, W is the smallest power of two with W²≥Z, and M is the slack dictionary size. The control and stride are optimistic lower accounts that omit the shared counts and additional work on row equations. The control is a comparison shape only for Q10. Its actual [sparse carry rule](I0183-slack-carries.md) can cost much less.

Use either H,J with no flags and n=2N or [the two half slacks](I0356-parity-pair.md) with R row flags and n=2N+2R. The latter includes both occurrences proving each flag Boolean. For unit numerators, the log-derivative check needs one ordinary early count vector, fixed before two independent poles. All honest counts are below the characteristic. For scalar products choose g digits per key with r bits per digit and capacity B−1=2^(rg)−1. In the dense case B>n. Otherwise L=floor(n/B) and b=ceil(log₂(min(L+1,M))). Each of L addresses has two early digits on the two halves of the index bits. Check their ranges with independent binary tables, using a common one when the dimensions agree. Every r here represents a code in one short word. The interpolation degree is 2^r−1.

## Costs omitted by a comparison of words

Count the number of multiplications at live binary merges on a single upward pass per test point, without padding. For n>0 scalar leaves count n−1. The table uses g trees of M leaves plus binary trees for the smaller address counts, if present. The weighted list needs its own tree. For a unit numerator and even n, the bottom n/2 merges use one product each and the next n/2−1 use three each. For the power proof form this unit tree per row, then multiply its numerator by the row weight. This takes 2C−2 per row, followed by three per interrow merge. The digit proof uses three per merge of 2R leaves. Keep the weight in the protocol at the correct level. If it is moved to the row boundary, a reduction must still authenticate those row products and the same powers. The comparison counts arithmetic, not an executed transcript.

Two independent points are needed for the stated squared scalar product loss. The reported bit count is floor(log₂(q²/D²)) for the largest relevant public product degree D and q=(2⁶⁴−59)². Do not transfer this number to fraction comparisons, early projections, interaction, opening soundness or Fiat–Shamir. Root powering, leaf construction and interpolation, table-side reciprocal reads, sumchecks in both directions, padding, memory transfers and the remaining proof are excluded from the upward counts.

## Using trace information

A full layout rounds the public Z bound up to a power of two. For a smaller branch on Q10 use the recorded maxima of Z and of floor(max(H,J)/2)+1, rounding each separately. For clipped records only the two aggregated high-byte histograms survive. If h is the largest byte, the half-slack alphabet (h+1)·2¹⁴ suffices. In a row with sum S of its 2C high bytes,

    2C Z ≤ 32768 S + C·65535.

Use the largest 2C bytes over the whole observed histogram as an upper bound on S. This deliberately loses row correlations. No inference about an unseen request follows. A smaller branch must be fixed with the input commitments and enforce its own tests. Use a complete fallback for any larger input.

[Reproduction and limitations](../../bench/akita-opening-chain/research/round-frontier/README.md) give the search and audit. The comparison identifies layouts worth further algebraic development.

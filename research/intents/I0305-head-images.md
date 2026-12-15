---
id: I0305
from: [I0001, I0053, I0085, I0097, I0111, I0146, I0184, I0257, I0266, I0302, I0303, I0304, F0674, F1106, F1666, F2119, F2125, F2129, F2142, O0113, E02446, E02449, E02450]
keywords: [tall matrix, gain-weighted norm, Q10, integer normalization, first maximum, vocabulary projection, Module-SIS, derived commitment, signed digit]
---

# Where can a registered linear image be smaller than a low-bit matrix?

Take an n by m weight matrix and a column of m inputs. First separate the cost of model authentication from the work required to compute the answer and certify the rest of inference. Use a rounded Q10 head with tied weights and the [unrounded comparison head](I0257-last-decision.md) as two different instances. Other weights and sequence lengths can change which part of the proof matters. A head-only replacement must still account for any use of W as an embedding.

## A width threshold

In the [integer image proposal](I0302-integer-image.md) let D denote the application ring length, q=⌈n/D⌉ and ρ the number of ring equations. The matrix A has ρq ring entries and T has ρm. One full-field coefficient needs 64 bits in the comparison. At b bits per original weight the logical crossover is exactly

    64ρDq < (bn−64ρD)m.

Even free access to A cannot give a strict scalar storage reduction if bn≤64ρD. With q large, the cost of the A part also imposes a width condition on m. A seed may save registration bytes yet leave work to evaluate the public matrix. Compare the contraction with [the carry calculation](I0304-carry-mask.md) and count both A and T when the verifier needs a joint authenticated evaluation. The best logical ring dimension can differ from that of the best physical catalog.

Choose a fixed reference row o for the relative test. Use n positions, with the zero reference retained. For step s the strict-prefix adjustment consumes s and a candidate unsigned w-bit gap contributes at most 2ʷ−1. For scores of absolute value at most M, honest gaps fit when 2M+s−1 < 2ʷ. The difference of two nonnegative adjusted gaps is bounded by their maximum. The relative kernel cap is therefore 2M+2ʷ−1+s even for admitted gaps that need not be honest. Treat a calibrated table width as a conditional input to the comparison. It does not establish extraction of those bounded integers or hardness of the application.

For the [known commitment route](I0303-derived-commitment.md), factor W and x in a common odd radix 2c+1 with digits of magnitude at most c. Use the absolute weight digit mass at each output degree, summed over features and overlapping input digits, then maximized over rows. Each signed 16-bit copy accepts mass at most ⌊32767/c⌋ for this independent box. F2129 applies separately per degree. Check the signed catalog for actual single-digit admission. In a representation registering each occupied block separately for each input digit, the number of images is at least

    dₓ ⌈nnz(W)/(D P)⌉.

Here D and P belong to the physical inner map, with DP scalar positions in a block. Every nonzero weight requires support at every nonzero input scale. This count forgets feature boundaries, row padding and collisions. It is deliberately optimistic. An action that derives one image from another needs a separate analysis.

## A sharp intermediate energy bound for Q10

For the [final normalized state](I0146-residual.md) put

    S = Σⱼ xⱼ² ≤ 2⁵⁶,   h = ⌊√(4S+4295)⌋,   q = ⌊(2³¹+h)/(2h)⌋,
    yⱼ = ⌊(q xⱼ gⱼ + 2²³)/2²⁴⌋.

Here q is the rounded reciprocal, unrelated to the number of ring columns. The inequality (2q−1)h≤2³¹ holds. For q≠3 one has q(h+1)≤1250000000. At q=3 use h≤429496729. The sharp bound is

    S q² ≤ E = 415051742431549359.

For attainment take 415 copies of 6710887, 601 copies of 6710886 and the eight entries 6710886±a for a in {2590,46,3,1}. This is a valid input at the relaxed final row. It does not follow that token inference reaches that input.

With |xⱼ|≤2²³ the individual bound |xⱼ q|≤2²⁹+2²² gives a separate alphabet for the expansion. For any weight vector v, including a difference of two registered rows, the [score bound](../Akita/HeadImages.lean) is

    |⟨v,y⟩| ≤ ⌊(⌊√(E Σⱼ(vⱼgⱼ)²)⌋ + 2²³ Σⱼ |vⱼ|)/2²⁴⌋.

Apply Cauchy before multiplying by the gains and account for every rounding error. The coordinate and energy bounds can have different extremizers. To test whether the width of the ordinary gap is necessary, use a high-energy direction of a row difference to choose x and replay the complete first-ID rule in integer arithmetic. The required unsigned width for that representation is distinct from a lower bound on proof size.

[Theorems F2143–F2151](../Akita/HeadImages.lean) and [axiom checks](../../bench/akita-opening-chain/results/head-images/axioms.log) cover the crossover, support, energy and rounding arguments. Admissibility of the authenticated inputs, the weight files and actual catalogs are separate conditions.

---
id: I0313
from: [I0001, I0042, I0072, I0119, I0257, I0305, I0312, F2193, F2203, O0121, E00911, E02492, E02494, E02495, E02496, E02497, E02498]
keywords: [low-bit integers, linear packing, quadratic extension, Kronecker substitution, dot product, residual, field capacity, exact decoder, pivot digit]
---

# How many bounded integer answers can one extension-valued linear reading retain?

The [unrestricted lower bound](I0312-shared-fibers.md) uses the ability to insert arbitrary field entries. A bounded integer table can change the answer substantially. Require exact recovery from a linear combination of the inputs. The answer has two coordinates modulo p=2⁶⁴−59, as in a quadratic extension. These are two coordinates for a read. They do not turn a 16-bit commitment digit into a 128-bit digit.

Compare [Kronecker substitution for small fields](https://arxiv.org/abs/0809.0063), [the earlier integer uniqueness question](I0042-packing.md) and [packing across Fold additions](I0072-pair-acc.md). Splitting one answer across two ordinary radix words by a bit extraction is generally nonlinear in the input to a dot product. Here only the decoder uses division.

## One digit in both coordinates

Translate each known output interval to start at zero. Pack side words A in [0,M), C in [0,N) and a pivot z in [0,B). These words may already be radix combinations of several answers. Use the two residues

    (A+M z, C+L z) mod p.

Take positive M and L with Mt≤p, N≤Lt and N+L(B−1)≤p. Read the canonical second coordinate v. It equals C+Lz as an integer. Set h=floor(v/L)−t+1. Since 0≤z−h<t, the canonical lift r of the first coordinate minus M h is A+M(z−h). This gives

    z=h+floor(r/M),    A=r mod M,    C=v−Lz.

The offset h may be negative. The intermediate r is in [0,p). For three 42-bit answers use M=N=B=2⁴² and L=t=2²¹. The first coordinate can wrap many times.

Each integer dot product with the same source can form part of this read. Combine the coefficient vectors with the prescribed integer weights before applying them to the source, then translate the output origins. F2209 proves the contraction rule. The corresponding basis pair can be read as one extension element. Multiplication by an arbitrary extension element changes both coordinates and generally destroys the required integer ranges. Apply decoding to the original readings or establish a fresh range theorem.

## Exact uniform capacity

For 1≤w≤63, take k=floor(127/w). Put floor(k/2) digits on each side, the remainder in the pivot, except that w=1 uses 62 digits per side and a three-bit pivot. The [checked assignment](../Akita/PivotPack.lean) uses powers of two for the multipliers and window when w≥2. For w=1 it uses t=3 and L=ceil(2⁶²/3). Because 2¹²⁷<p²<2¹²⁸, no encoding can fit another independent w-bit digit into the same pair of residues.

| Bits per answer | Two separate packs of whole answers | Shared pivot | Possible use |
|---|---:|---:|---|
| 1 | 126 | 127 | Indicators |
| 12 | 10 | 10 | Clamped 12-bit values |
| 13 | 8 | 9 | Signed model weights |
| 16 | 6 | 7 | Short trace words |
| 30 | 4 | 4 | One-sided Q10 head residual alphabet |
| 38 | 2 | 3 | One-sided Maverick head residual alphabet |
| 42 | 2 | 3 | Bounded products |

An identity mask on nine independent 13-bit entries is a simple separation from the unrestricted nine-row requirement. Counting only total bits can also be wrong. The 63, 32 and 32-bit box has 2¹²⁷ elements, yet an additive first coordinate has a difference set covering the whole prime field. Extending its domain to the whole field must preserve injectivity. That would need p·2⁶⁴ labels, greater than p². This excludes all linear codes in that example.

## Which proof equations can use it?

To reject every nonzero integer error vector in |eᵢ|≤Hᵢ, a linear code needs injectivity on the one-sided box 0≤zᵢ≤Hᵢ. These conditions are equivalent by taking differences and by decomposing a residual into positive and negative parts. Recovering the signed errors themselves would require a larger box.

For the [Maverick head](I0257-last-decision.md), take the signed score bound H=5120·2047·4096 and any 37-bit unsigned proposed gap. Even an incorrect equation has absolute error at most 2H+2³⁷, below 2³⁸. For [the registered Q10 head](../observations/O0121-head-images.md), the conditional cap is 231224404 and the gap has 29 bits. The correction from the rounded winning score and strict comparison is at most 1024. The error bound 2·231224404+2²⁹+1023 is below 2³⁰. In both cases prior authentication of the score bounds, declared winner, range restrictions and decoding convention remains necessary.

A packed reading can be useful when individual outputs must be recovered after a common integer contraction, or a deterministic zero test must survive until the next source is bound. If only testing fixed field claims, compare against one fresh random mix. A packed test can replace several literal comparisons without saving any work against that control. Recount all range proofs, disclosure and input-dependent coefficients. The common terminal of [I0311](I0311-model-mask.md) already uses a general extension challenge and does not inherit these bounds.

[Theorems F2208–F2221](../Akita/PivotPack.lean) and [axiom checks](../../bench/akita-opening-chain/results/pivot-pack/axioms.log) cover decoding, the finite certificate, capacity, a mixed-width obstruction and the integer comparisons. The head examples are conditional applications.

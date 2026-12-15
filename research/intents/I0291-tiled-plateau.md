---
id: I0291
from: [I0001, I0144, I0149, I0172, I0265, I0266, I0268, I0274, I0278, I0285, I0286, I0287, I0288, I0290, F0058, F1972, F1974, F1988, F2012, F2013, F2015, F2016, F2021, E02367, E02368, E02369, E02370, E02371, E02375, E02376, E02378]
keywords: [constant plateau, quantized attention, single byte, modular quotient, grouped inequality, residual window, packing lower bound, Akita]
---

# Can one byte prove gaps spanning hundreds of different bins?

Suppose the indexed map e vanishes from bin J>0 onwards. Subtract a constant tail first if necessary and restore its contribution separately. The [reflected quotient](I0290-reverse-quotient.md) keeps almost all of a wide shift implicit. Can the digits of the quotient itself which distinguish equal outputs be discarded as well? Pay for proving which part was discarded.

## One affine residual

Let L be the width of a fine bin. Reserve q=−1 at one zero of every live row. Allow 0≤q<J on the fine part and J≤q<J+S on the plateau, with S>1. For a centered w-bit source use J+S=2^w−1 and store q+1−2^(w−1). Define a=D−Lq for the candidate gap D. Its public alphabet is

    {L} ∪ ⋃_{0≤t<K} [tSL,tSL+L).

Given an honest ordinary gap D=Lj+r with 0≤r<L and j<J+KS, take q=j for j<J and q=J+((j−J) mod S) otherwise. Then a=r or a=tSL+r. At the marked zero take q=−1 and a=L. Ordinary zero is available on every other tie. The output address on the second key is zero at the mark and q elsewhere.

At a fine address, a high window would be disastrous. For example q=J−1 and a=SL gives a zero output at a positive label whenever e(J−1)≠0. Neither membership by itself nor perfect mark counts detect this pair.

## A sum must fit inside the empty interval

For a public tile T of at most R positions certify

    G_T = Σ_{i∈T} aᵢ [qᵢ<J] = u_T+B v_T,    0≤u_T<B,   0≤v_T<H′,
    R L < H′B ≤ S L.

The sum includes the mark. Because the first keys are nonnegative integers and there is a gap between L and SL, a single high window on the fine side violates the bound. Lift the sum using all positions even before proving maximum attainment. The strict inequality on the left allows a tile entirely made of marks. With H′=1 just check the virtual low word. A single high digit otherwise suffices at the examples below.

Use [the affine lookup](I0286-affine-lookup.md). Store H live rows, N live pairs, one translated quotient per pair and any tile high words before projecting any input. Fix the row candidates, all sources and counts in their prescribed order. Here are two ways to fit the second key into the dictionary.

- When M=J+S≤L use b=L−1−q and require all b hits in [L−M,L]. This interval lies in the first window and its extra symbol L.
- When M>L use b=L+1+q and require all b hits in [L,L+M] with L+M<SL. Demand N−H hits of (L,L+M] in the b role and N−H across both roles. This excludes every ordinary b-only symbol from a.

Use a unit direction on both roles plus an independent b-only unit. Require H b hits on L and 2H total hits on L. These are small integer counts below the characteristic. Include all other cross totals of the required columns. In particular a contribution of e on a need not be zero. For the first case define any values outside the legal second interval, including a fixed extension of the indicator to malformed keys.

An early range reduction checks the tile digits and the other row inputs. Take u_T as a virtual source G_T−B v_T. Its projected occurrence at the range endpoint is a sum of fixed multiples η_T G_T plus the high terms. Use the table function [q<J] with weight η_T a on b only. The actual G_T values are already determined by the fixed sources. No free choice of tile sums is permitted at the endpoint. Include the projected maximum test with weight χᵢ+L−a and the projected exponential with its actual value weight. Bind unknown cross totals before drawing the affine coefficients. Fix the histogram before both poles. In particular the proof of each early range and projection must itself be valid when the final continuation is checked.

First infer membership and the two roles, then the integer tile bounds. On every b mark the tile implication gives a≤L. This is the entire nonnegativity requirement of [the extremal argument](I0287-extremal-mark.md), which now forces one b mark per row with a=L. [F2012](../Akita/ReverseQuotient.lean) excludes an orphan a=L. Attainment identifies the maximum candidate with an actual score, even though that candidate was initially an arbitrary field value. Finally lift D=a+Lq. An ordinary fine code must have a<L. A coarse code already implies D≥JL. Both give the correct label and every gap is nonnegative.

## Size and optimality

| Quantity | Q10 | Clipped attention |
|---|---:|---:|
| L, J | 1048576, 63 | 128, 2307 |
| Source bits | 8 | 12 |
| S, K | 192, 4 | 1788, 4686 |
| Exclusive bound on ordinary gaps | 871366656 | 1072752000 |
| Residual keys with mark | 4194305 | 599809 |
| Union of both alphabets | 4194305 | 603904 |
| R, B, H′ | 128, 65536, 2049 | 256, 65536, 1 |
| Range occurrences per full tile | 2 | 1 |

For every t<K take all L gaps (J+tS)L+r. Any exact encoding with a=D−Lq and plateau codes in an interval of S consecutive integers must use KL distinct residuals. Different r cannot agree modulo L. A difference of S bins cannot be canceled by changing q within the interval. With the extra reserved symbol the construction therefore attains the minimum KL+1. It suffices to require coverage through the end of the final sampled bin. If that bin is only partially needed, remove its unused remainder positions when no later bin depends on them. The bound does not apply to joint decoding of two labels or arbitrary source transformations.

## Costs still open

In an aligned power-of-two mirror, a tile coefficient η indexed by the high coordinates can multiply the terminal equality vector on those coordinates without changing the separation of the low key axis. It adds a different score mask. Price its transpose even if the same physical dot product is used. Include the tail, padding, range tree, earlier counts, endpoints and choice of Akita catalog. The large side has constant weight and can use integer multiplicities while the small side uses full weighted sums. Raw alphabet size alone cannot decide the tradeoff.

[F2023–F2032](../Akita/TiledPlateau.lean) and [axiom checks](../../bench/akita-opening-chain/results/tiled-plateau/axioms.log) cover the integer implications, modular tile and gap lifts, honest construction, counterexample and packing bound. These results assume the indicated projected equations and membership. They do not implement or analyze the full noninteractive composition. The Q10 gap limit is a coverage choice for the recorded examples, with a wider fallback needed on other inputs.

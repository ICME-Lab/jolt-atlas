---
id: I0669
from: [I0001, I0406, I0432, I0435, I0661, I0662, I0666, I0668, F2959, F4523, F4527, F4529, F4530, F4559, F4571, F4576, O0360, E04735, E04739, E04742, E04743, E04744]
keywords: [output-aware quantization, weighted average, integer simplex, corner response, single carry, rounding bias, uniform discrepancy, coarse grid]
---

# What can quantization preserve by storing the rounded corner answers?

[The exact BF16 example](../observations/O0360-dyadic-rows.md) makes a uniform weight error an imperfect guide to a rounded output. Measure a proposed grid by the actual response of one specified operator, on the entire declared input set. The final quality constraint on a full model remains separate.

Let x be nonnegative integers with Σxᵢ=M>0. A column response is floor(N(x)/D) where N(x)=b+Σxᵢwᵢ and D>0. Finite dyadic targets admit this description after clearing their denominators. Call the values at M eᵢ the corner answers cᵢ. Ask how much of the response we can obtain by computing only the small projected integer h=Σxᵢcᵢ.

1. Derive the exact error of a candidate rounded read in terms of the error and remainder together. Allow a chosen output tolerance and a common adjustable bias.
2. Check if the remaining uncertainty given the corner read can always be reduced to one bit. Characterize the arithmetic in which this bit is a single threshold comparison.
3. Compare the resulting class to all coefficients of step g at denominator gM with arbitrary integer bias, including any common coefficient offset absorbed by the mass. Detect when even this class is insufficient for exact agreement.

Fractional precision, tie convention, valid row domain and every later consumer of the numerator are part of the comparison. A uniform one-unit change in this one read need not preserve any downstream decision.

## Exact responses

[F4577–F4583](../Akita/CornerReads.lean) include the uniform tolerance tests. For a candidate numerator n, denominator D, positive fine scale H and fine numerator Hn+E, the output discrepancy is at most t precisely when

    −t HD ≤ H(n mod D)+E < (t+1)HD.

An unrestricted common bias for numerators n(x) targeting y(x) exists iff all pairwise differences of D y(x)−n(x) are strictly less than (2t+1)D. These statements work on signed values. The second concerns a nonempty input set, with no need for it to be finite.

For a nonnegative mass row, write N(M eᵢ)=D cᵢ+rᵢ with 0≤rᵢ<D. Put R=Σxᵢrᵢ. Then

    M N(x) = D h + R,    0 ≤ R < DM.
    floor(N(x)/D) = floor(h/M) + [R ≥ D(M−(h mod M))].

Thus the rounded corners alone admit a uniform error at most one output unit, including for signed numerators. More generally any fixed integer phase 0≤s<M gives the same guarantee for floor((h+s)/M). The comparison bit requires a genuine additional read unless determined by existing information.

## Limits of ordinary rounding

[F4584–F4587](../Akita/CoarsePhase.lean) characterize a target response f, which can be arbitrary. Define cᵢ=f(M eᵢ). For any g>0 there exist integer coefficients B and bias b with

    f(x) = floor((g ΣxᵢBᵢ+b)/(gM))

on the full simplex iff one constant phase s in [0,M) yields f(x)=floor((h+s)/M) for all x. Indeed the corners determine B up to a common integer shift, which changes the bias by an integer multiple of gM. The phase is what remains. Equivalently the diameter of M f(x)−h(x) must be strictly below M.

This gives a pair certificate of failure. In particular two rows with identical h but different responses exclude every member of the ordinary family. For the [selected dyadic example](../observations/O0360-dyadic-rows.md) the structured grid attains zero error and the best ordinary grid attains worst-case error exactly one. These are local response units. At quarter precision that is an absolute output change of 1/4. The cost of rounding an actual model to any new grid has to include model quality and any increase in register width.

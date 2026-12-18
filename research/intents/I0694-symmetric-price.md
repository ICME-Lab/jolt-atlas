---
id: I0694
from: [I0278, I0376, I0439, I0455, I0518, I0521, I0529, I0608, I0658, I0684, I0691, I0692, I0693, F0810, F1881, F2583, F2994, F3105, F3482, F3483, F3498, F3558, F3559, F3914, F4507, F4755, F4832, F4845, F4857, E04893, E04894, E04895, E04896]
keywords: [symmetric Gram, discrete conjugate, diagonal budget, integer accumulator, signed partial sum, mixed high digit, sharp bound, adjacent integers]
---

# How much can an off-diagonal exceed the two diagonal entries?

For the [coarse projection](I0691-coarse-moment.md) at a common time point one may use the [packed upper triangle](../Akita/NestedGram.lean). Write v=Kh+u with fixed K>0. At two times the mixed entry needed off the diagonal is hv′+h′v. The diagonal sum is known from the short moment. Bound the absolute value of every partial sum before field-valued weights using the diagonal values and the high digits.

Seek the least correction f depending only on one high word for

    2|hv′+h′v| ≤ 2hv+f(u)+2h′v′+f(u′).

Include both signs and do not assume f is even. Compare an unrestricted integer high alphabet to |u|≤K. Determine whether a bound for arbitrary words can also be attained by canonical normalized inputs with short moments.

## Exact one-word correction

[F4861–F4865](../Akita/SymmetricPrice.lean) show that the least f, pointwise on any allowed high alphabet, is

    f(u) = max over integer r of (2ru−Kr²).

Evaluate at r nearest to u/K. This is the [discrete conjugate](https://kzmurota.fpark.tmu.ac.jp/paper/DCAbonn09.pdf#page=16) of the integer quadratic at twice u. Necessity uses only u′=u, h=−r, h′=0. Sufficiency uses the maximizing inequality at the signed differences and the negative sum. For |u|≤K the answer is max(0,2|u|−K). This minimality concerns a universal pointwise charge. Additional joint constraints on complete rows can lower their total price.

The corrected diagonal charges are nonnegative. Sum on a subset and extend both charges to the entire row. With t=Σ hv−KA and similarly t′, [F4866–F4870](../Akita/SymmetricSums.lean) bound every such partial sum in magnitude by

    2KA + t+t′ + (Σ f(u)+Σ f(u′))/2.

At U≤K replace the last term by n max(0,2U−K). For n=1024, A=2²⁶, K=U=32767 and |t|,|t′|≤4096 the uniform cap is 4397945854976, inside signed 43 bits. Bounding the two products separately with W=262656 gives 4432338089984, above the positive end of that range. This saving assumes symmetric accumulation before applying field weights. Independent accumulations, formation of the pair itself, and a claim about the speed of a device all need separate checks.

## Sharpness with deterministic rounding

At U=K and t=t′=0 take A=n b² with positive even n, integer b>1 and B>b+1. In each pair of coordinates use

| Row | h | u | l |
|---|---|---|---|
| First | (b,b) | (K,−K) | (−1,1) |
| Second | (b+1,b−1) | (−K,K) | (b−1,−(b+1)) |

Set X=2BKh+Bu+l. In both rows the low dot with the direction vanishes. [F4871–F4874](../Akita/SymmetricSharp.lean) verify both canonical codes at scale 2BK with all cells strict and the full symmetric sum equal to 2KA+nK. Thus the worst digit distribution does not require a single half tie. The upper bound at a nonzero moment ceiling need not be attained.

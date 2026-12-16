---
id: I0489
from: [I0001, I0146, I0147, I0432, I0442, I0443, I0446, I0447, I0457, I0468, I0471, I0480, I0481, I0488, F0669, F0670, F0672, F3223, F3278, F3279, F3280, O0005, O0194, O0195, O0201, E03475, E03476, E03478, E03479]
keywords: [modular rounding, Akita, finite field, centered residual, shared digit, canonical interval, modular inference]
---

# Can the native field be the accumulator of the model?

For [virtual SwiGLU](I0443-virtual-swiglu.md) and [cubic channels](I0488-cubic-read.md) a correct integer lift of the final large dot can rule out a useful precision. Make the field reduction part of a new deterministic inference rule and separately ask how it affects model quality. Any arithmetic using an unwrapped input semantically, such as ordering a Gate key, retains all its earlier obligations.

## Exact rule

Choose a positive stride d, bias b and 0 ≤ e < d with P=2bd−e. Given the integer skip s and the contribution numerator A, set

    L = A + d(s+b) + floor(d/2)
    C = L mod P,    x = floor(C/d)−b,    r = C mod d.

Verify x in [−b,b), r in [0,d) with only the positive endpoint x=b−1 restricted to r<d−e. Verify L = r+d(x+b) in the base field. By [F3327–F3329](../Akita/ModularRound.lean) this is equivalent to the declared function for any integer A. For e>0 the two combinations (x,r)=(−b,0) and (b−1,d−e) would otherwise pass the same equation. In fact there are e such alias pairs. Inside 0≤L<P the result equals ordinary residual addition rounded with ties upward. Outside it the specification can change inference sharply. Count any such event on actual trajectories. A deterministic integer prediction t from prior authenticated data can move the window by using s−t and adding t back. Account for the range of x−t, the prediction and the resulting state.

## Use the 59-code gap

Set d=2⁴⁰, b=2²³ and e=59. With the original low word l in [0,65536) let x=l−32768+65536H. By F3330 require |H|≤128 and two half-range exceptions. At H=−128 check l≥32768. At H=128 check l<32768. One public option is to disclose the exceptional lows and check them at the authenticated addresses. All other lows require the ordinary 16-bit test. The top is precisely H=128 and l=32767. [F0672](../Akita/Residue.lean) still gives energy at most 2⁵⁶ for 1024 coordinates. The [small normalizer](I0471-small-norm.md) has room for the exceptional input correction square. Retain its separate Y bounds. The signed delta may exceed 24 bits, so keep any bound needed by other equations that use the delta as a signed integer.

For both components of a [guarded pair](I0480-guarded-pair.md) keep C₀=C₁=16777215 as the high stride. All five range roles and the ordinary linear equations are unchanged. Their largest possible remainder is 2⁴⁰−256. When marking a pair, keep the existing public bytes and switches but set the switch stride of each top component to 65476 instead of 65535. By F3331–F3332 this covers exactly the shortened interval. A pair can always be marked. Authenticate the marks, exceptional lows, unaltered target stride d and switches with their original chronology. Prove multiplicity and row membership as before. Any public exception costs bandwidth and reveals the corresponding inputs. [Axiom audit](../../bench/akita-opening-chain/results/modular-round/axioms.log).

This replaces a proof of the magnitude of the full numerator in this model. It does not turn weak openings into exact evaluations or give a cost estimate. At stride 2^k and Q10 the window half-width is about 2^(53−k) in real units. At higher k examine which outputs cross the boundary and how the narrower output can be authenticated. The five-word layout here applies only at k=40. Preserve fixed histories, reference likelihood, task performance and complete prover costs in any comparison.

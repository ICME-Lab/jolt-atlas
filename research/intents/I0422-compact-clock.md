---
id: I0422
from: [I0001, I0244, I0399, I0406, I0417, I0421, F0058, F2827, F2828, F2830, F2835, F2836, F2837, F2838, F2839, F2840, O0147, E02931, E02933]
keywords: [Gated DeltaNet, phase carry, compact clock, aligned right shift, virtual quotient, wraparound, Akita]
---

# Can two phase words retain the error guarantee?

Use the logit ranges, learning coefficient, normalized pair C,T and exponent sum E of the [fine clock](I0421-fine-clock.md). Keep the W=12, H=32 state. Change tick resolution and rounding. A high-resolution coefficient inside every state entry is unnecessary for this rule.

## Quantization

Let F=2³², S=2³¹, p=CT. Given phase R in [0,F), new phase R′ and exponent jump j, form U=R′−R+jF virtually. Require 0≤j≤16 everywhere, and 0≤j≤1 whenever the exponent calls for a right shift.

1. At E≥−2 take min(16F,p·2^(E+2)), using the same mark at E=3 and the same cap for E≥4. There is no need to evaluate an unbounded power. The cap and zero tails are unchanged.
2. At E<−2 set d=−E−2. For 1≤d≤31 require U=RN(p/2^d). At d=32 use exactly the threshold bit for p≥2³¹. For d≥33 use zero.
3. Increase n by j. Obtain the state mantissa in [32,64] by the same midpoint rule with the high eleven bits of the phase. A 65536-row table can use the high word directly, returning the mantissa for the corresponding 11-bit or 16-bit midpoint. Pin which version is used. An extra column in an existing table can affect packing or opening cost.

## Why one bit less alignment works

On d=1 through 31 check the 31-bit key

    a = 2^(31−d) p + 2³⁰ − S U.

Its high 15 bits are an early field with a lookup. The low 16 bits use a second, virtual lookup. Write x=2^(31−d)p+2³⁰. Then 59≤x≤2⁶². Even with dishonest advice −2⁶³<SU+a<2⁶⁴. Since the prime is 2⁶⁴−59, the two sides cannot differ by a nonzero multiple of it. F2842–F2844 prove exact rounding and F2847 gives completeness of the carry. With 32-bit alignment, changing j by one instead changes the field residual by only 59. F2841 gives an explicit false carry with C=T=32768. This rules out that shortcut without extra tests.

F2845–F2846 check mark, zero and direct increments. F2848 proves the short decompositions. For one fixed schedule the combined field expression for the residual can use q·p+b−l·U. On the rounded route take q=2^(31−d), b=2³⁰ and l=S. On the exact routes take l=1, q the direct multiplier or zero and b the corresponding zero, mark or cap. Force the full residual to vanish on each exact route. Without this extra gate the short range alone would allow slack. Use two early phase words and one high remainder word, with two phase and two residual lookups. Charge products, public schedule lookup, all branch and exponent tests, the mark, shared softplus table, signed input and bias rounding, opening joins and the remaining obligations from I0421. The virtual quotient needs no separate range or increment source.

## Accuracy at the same logit

At most 2⁻³³ is added to the affine rate bound per uncapped step. F2849–F2850 keep live log drift below 1/1300 for up to 2²⁰ steps. F2851–F2852 give the same 1/30 relative error on each surviving weight. The endpoint errors, normalized mantissas, saturation logic, active interval and input domain have to meet the stated hypotheses. The comparison covers neither omitted writes nor changed feedback.

See [Lean facts](../Akita/CompactClock.lean) and [axioms](../../bench/akita-opening-chain/results/compact-clock/axioms.log).

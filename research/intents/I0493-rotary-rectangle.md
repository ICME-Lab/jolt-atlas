---
id: I0493
from: [I0001, I0110, I0145, I0148, I0150, I0165, I0168, I0169, I0242, I0268, I0491, I0492, F0342, F0343, F0344, F0346, F0347, F0350, F0659, F3337, F3338, F3339, O0203, O0204, E01076, E03497, E03500, E03501, E03505, E03506, E03507, E03508]
keywords: [Q10 attention, RoPE, Gaussian integers, normalization remainder, gain divisibility, sparse filters, range products, head energy]
---

# How many unary range tests do the two exact Q10 roundings require?

Keep the [original attention](I0150-shared-attention.md) on every prompt and response position. The [older rotation proof](I0110-rotation.md) removes a rounded quotient but starts from precise input and output bounds. The [matrix check](I0491-short-rectangle.md) recovers only a much looser interval. Can the 128-wide norm and the integer equation close this gap?

## Tightening only where necessary

Use 1024 columns per matrix by joining eight heads. Fix all lows L and corrections H, with |H|≤127, before drawing the two sets of short polynomial words. Choose K=1024·65535. The two unsigned words l+2047h−K with l,h in [0,65535] cover exactly [−K,K]. F3337 gives |L|≤4K except for the rectangle and evaluation errors. Use an exact fallback for a failed block. Every path must bind to the original input. The representation L+65536H need not be canonical. Subsequent uses must agree on the recomposition.

Use C=2²⁸+2²³. Then |L+65536H|≤C and 128C²<P. A verified head energy S equal to the field sum of the squares and bounded by 2⁴⁶ recovers the true sum and bounds every coordinate by 2²³. A strict bound on S suffices for strict endpoints. This also works for V when adding a separate energy test. Keep the old range proof when a required energy bound fails. Reuse the Q/K scale proof subject to the new cap, the registered gain bound and correct rounding. No argument here removes those checks.

For each Q or K pair, let X be the projection, σ the original head scale, g the gain, D=2²⁴, R=c+is the Q4 rotation. Use

    raw = Xσg + D/2,   e = raw mod D,   Y = (raw−e)/D,
    Z = floor((RY+8)/16),   t = RY−16Z.

Each offset acts componentwise. Keep Z with the loose bound C. Factor R=FG as in I0110. With λ=gcd(c,s,16), use F=λ(1+i) when c/λ and s/λ are both odd, F=λ otherwise. Require F≠0, F dividing 16, G of odd norm and |c|,|s|≤16 in registration. The two components of t must lie in [−8,8), be multiples of λ and have the same parity after dividing by λ when F contains 1+i. At λ=16 the pair vanishes.

## One full scalar and shorter symbols

Let p=gcd(g,256) for each gain independently. F0347 gives p dividing e. Use e=p(l+65536h) with 0≤l<65536 and 0≤h<256/p. Bind the h and t symbols in advance, including the correct roles. Use the field expression

    l = (raw − D R⁻¹(16Z+t))/p − 65536h

in the scalar product. Multiplying by p and R gives the composed equation by F3350. This requires a nonzero registered determinant. The original norm bound F0344 gives |raw−e|<2⁴⁵. Both sides of R(raw−e)=D(16Z+t) now lift to integers. In particular |Z|≤2²². By F0342 the image test on t implies that Y is integral. F0346 then gives both original roundings, including negative ties. The proof can omit Y. Registering another scale or ignoring a parity class invalidates this inference.

For the output, retain the two unsigned slacks of the weighted mean with 0<d≤130048 and |n|≤2⁴⁷. Even an initial output of magnitude C is sufficient to recover the exact quotient. If each V has magnitude at most 2²³ and weights are nonnegative, |n|≤d·2²³ and the rounded result is in the same integer interval. Wider slacks require a separate path. A changed low width also requires revisiting every projection and high correction that formerly consumed an individual low or a fixed bit of it.

[F3345–F3351](../Akita/RotaryRectangle.lean) and the [axiom check](../../bench/akita-opening-chain/results/rotary-rectangle/axioms.log) cover the arithmetic steps. [O0205](../observations/O0205-rotary-rectangle.md) counts ordinary and grouped requests to the range comparison. Still charge the early h and t sources, any replacement directory and energy checks, projections, histogram, terminal reads and response binding. A short projection does not make a signed source shorter on its own.

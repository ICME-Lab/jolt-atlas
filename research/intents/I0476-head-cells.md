---
id: I0476
from: [I0001, I0147, I0165, I0205, I0357, I0412, I0414, I0419, I0425, I0432, I0435, I0443, I0472, I0473, I0474, I0475, F0049, F0058, F1749, F2806, F3201, F3240, F3252, F3253, F3258, O0188, O0189, E03369, E03370, E03371, E03372, E03375]
keywords: [Qwen3-0.6B, raw QK, integer RMSNorm, rotary embedding, variable divisor, energy interval, threshold table, challenge subring, coefficient packing]
---

# Can one small table remove the public head energies?

In the [raw Q/K rule](I0474-raw-head.md) the packing argument initially applied to a constant denominator J. With [one divisor per orbit](I0475-orbit-divisor.md), design a different integer function. Aim for two ordinary range occurrences per rotated channel and a short row label, including on the longest trajectories. The full field proof and verifier cost remain questions.

## One table for many weight scales

Let b be 1024, 2048 or 4096 for one head. The [model certificate](../observations/O0189-raw-head.md) gives a uniform cap for the raw squared norm S, conditional on the hidden normalization. Write

    R = S + 4295 b²/32,    d² = 2¹⁹R,    J = 4294639621.

Require the cap on R to be strictly below P=2⁶⁴−59. Register a head shift ν≥0 up to 10 such that 2¹⁹R≤(2^ν J)² at the cap. Take the unique k with J/2 < d/2ᵏ ≤ J. Choose the nearest prime q=65536+65535c from the [upper-half list](../../bench/akita-opening-chain/results/head-cells/primes.csv), with ties to the smaller prime. The list uses 32768≤c≤65536, q≡5 mod 8 and J/2<q≤J. The same list works for every k.

For adjacent candidates q₀<q₁ the last R preferring q₀ has value floor((q₀+q₁)² 2^(2k−21)). Clip to the current dyadic band and to 140738560≤R<P. The lower band boundary is strict and the upper inclusive. This specifies disjoint integer cells [L,U] without a floating root. Each cell fixes k, c and q. [O0190](../observations/O0190-head-cells.md) checks the finite table, its prime witnesses, the maximum width and the upper endpoint inequality below.

For a supplied label use the range relation on R−L and U−R with each distance in [0,2⁵⁷). F3259 lifts the sum first. It must equal U−L as an ordinary integer. Now L plus the first distance is already canonical, hence equals R. This also works for U=P−1. Each distance can use three 16-bit digits and a nine-bit top digit. In a field protocol each top digit needs its own exact small range.

## One matrix and one row multiplier

For each signed gain and phase product a from g26 define A=floor(a/t+1/2) with t=2^ν. Include the sign before rounding. Define C for the second term in the same way. These two weight and position arrays are public functions at registration. Set

    m = 2^(ν−k),    N = m(Ax+Cy),    y' = floor((N+floor(q/2))/q),

where x,y are the two unrounded coordinates of Z. Since k≤ν, m is an integer. The table can return 2⁻ᵏ in the field. Multiply by the registered t. A second candidate chooses a finer shift max(0,ν−4) whenever that shift is at least k. The dynamic control uses max(0,k). Those choices add scale-dependent matrix reads to the terminal.

The unrounded perturbation from the coefficient step alone, using d as the divisor, is at most t/1024. Indeed the signed rounding errors after scaling back have length at most t/√2, the input pair has length at most √R, and d=√(2¹⁹R). The remaining relative multiplier error is |d/(2ᵏq)−1|. These estimates omit the changes to Y, W, gain codes, phase codes and the final rounding.

## From the row to the signed source

The table satisfies (720m)²U ≤ (qt)². Also |A|t and |C|t are at most 1200000 at the tested gains. F3260–F3261 give |N|≤3334q independently of a claimed output. Commit the signed output v and a 16-bit high digit H before the challenges. Use a second virtual key

    l = N + floor(q/2) − qv − cH.

Check 0≤l,H<65536. The integer r=l+cH is in [0,q) and covers the entire interval by [F1749](../Akita/IntervalStride.lean). The split need not be unique. F3262 bounds N+floor(q/2)−r before v is lifted. Require the [carrier class](I0475-orbit-divisor.md) to be aligned to this row, with κ≤102 and a recomposed product cap at most 1108343775 or a new valid room calculation. Apply F3258, then F3263. This recovers the exact prescribed output and |y'|≤3335 from an actual surviving weak certificate. A different arbitrary field candidate need not obey this implication. See [I0473](I0473-weak-checkpoint.md).

## What must be priced

One row of 128 channels uses 256 channel ranges and eight distance ranges plus one label occurrence. Binding the label and all column outputs needs either physical words or the required projected reads. The field proof must tie S to the raw product, check the sum of squares, obtain the label coefficients at the right times and authenticate both matrix projections. The residual reduction is linear in the raw products only after the scalar factors are fixed. Products of separately extended off-cube functions do not give the corresponding grid product. A [weighted lookup](I0443-virtual-swiglu.md) for the row table needs independent claims for the directions used. Include those and any extra checkpoint, registration, padding and verifier work before claiming savings.

The [formal statements](../Akita/HeadCells.lean) and [axiom audit](../../bench/akita-opening-chain/results/head-cells/axioms.log) cover the conditional arithmetic. The finite scan checks the model and table hypotheses separately. The [frozen-input scores](../observations/O0190-head-cells.md) motivate pricing the fixed shift before adding an adaptive one. Revisit the 129 reduced-precision heads if a modular norm condition can remove their loss.

The [24-bit grid comparison](../observations/O0239-oblique-pair.md) showed a large penalty from taking the coefficient shift against the head cap at the shorter scale. The favorable result at 32 bits does not transfer automatically.

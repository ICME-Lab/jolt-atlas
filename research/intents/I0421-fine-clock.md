---
id: I0421
from: [I0001, I0165, I0244, I0398, I0399, I0401, I0406, I0417, I0420, F2681, F2682, F2684, F2819, O0146, E02918, E02919, E02920, E02921, E02922, E02923, E02925, E02926]
keywords: [Gated DeltaNet, log clock, slow decay, normalized mantissa, softplus, field lift, phase, Akita]
---

# Can a short state coefficient remember very slow decay?

[The observed recurrent gates](../observations/O0146-qwen-gates.md) vary by orders of magnitude. Rounding the decay or the log increment independently at a fixed small width can freeze the clock. Separate the accuracy of timekeeping from the width of the coefficient inside every state numerator. Use the [W=12 window](I0399-delta-clock.md) with [innovation rounding](I0417-delta-innovation.md). Everything below proposes new integer semantics. The comparison is with the ideal real-valued gates at the same Q10 logit including bias.

## One shared nonlinear table

Let x=X/1024, c=exp(A_log)/log(2), t=log(1+exp x). The ideal increment in bits is ct. Register the positive learned coefficient as C·2^(e_c−15), using a normalized 16-bit mantissa with nearest rounding and upward ties, moving 65536 to 32768 at the next exponent. Require e_c in [−8,8] and c≤512. Use the following public routes.

- For −32768≤X<32768 use the same 65536-row table for every head, with normalized pair T,e_t for t. Use the same rounding and normalization.
- For X<−32768 emit zero. For 32768≤X<2²² use T=floor(X/2^j) in [32768,65536) with 0≤j≤6 and e_t=5+j. Here the positive part is accurate enough. For X≥2²² emit the cap 16 in bits. With c≥2⁻⁸ the ideal increment there is at least 16. The endpoints of the observed coefficient range meet these conditions.
- Use F=2⁵⁹ integer ticks per bit. When E=e_c+e_t belongs to [−29,2], use D=CT·2^(E+29). At E=3 use the same rule only when CT<2³¹. Otherwise at E=3 or higher use 16F. Register B=ceil(2³¹/C), stored as B−1. The test of T−B+65536(1−mark) in [0,65536) binds the binary mark to the missing product comparison (F2827).
- At E<−29 let d=−29−E. Use D=C·RN(T/2^d). For d≥17 this is zero. Otherwise with L=2^d and q=65536/L check the quotient and q(T+L/2)−65536U as unsigned 16-bit values for U=RN(T/L). F2828 lifts even a dishonest quotient. F2829 bounds the ordinary product. A schedule table binds the exponent, binary mark, branch and scale. Its input must be bound to both exponents. Inactive outputs need a specified value or a gated check. All signed input bounds, tail tests and shifts must be checked separately.

## State and lifting

Initialize R=n=0. For every step impose R+D=R′+jF, 0≤R,R′<F and 0≤j≤16. Increase n by j. F2830 lifts this equation in the field of order 2⁶⁴−59 because 17F is below the prime. Use

    i = floor(R′/2⁴⁸),   s = RN(32·2^((i+1/2)/2048)).

The table is monotone with endpoints 32,64. Thus 2ⁿs is nondecreasing across a phase wrap as well. Use the initial value 32. The 16-bit cap expires all predecessors at the current read. It can change the phase of future reads and is part of the integer function. There is no assumption about matching the uncompensated phase after a cap.

F2831 checks the decomposition of R into three 16-bit words and one 11-bit word. The top word returns s in the same lookup. The low word is the prefix of D−jF plus initial phase minus the other digits at their places. F2832 moves this prefix to a suffix of projection coefficients. This can avoid a separate early low-word source if the projected products and lookup input are bound consistently. It saves neither the low-word test nor the product reductions. Charge the top and two middle sources, four phase lookups, schedule with j, C and B, shared softplus lookup, mark test, shift tests, selectors, products, edge reads, accumulated exponent, powers, table authentication and all joins. The operation count per head and token is distinct from work per state entry.

## Conditional error budget

See [F2827–F2840](../Akita/FineClock.lean) and the [axiom report](../../bench/akita-opening-chain/results/fine-clock/axioms.log). Analytic bounds assume the stated table inequalities. The finite tables and wiring do not follow just from these lemmas.

1. Both softplus tails differ from the positive part by at most 2⁻⁴⁶ (F2833). Nearest and floor in a normalized bin respectively cost at most 1/65536 and 1/32768 relative (F2834). Assume the reconstructed coefficient C′ and true c are bounded by 512 with |C′−c|≤c/65536. For reconstructed T′ use |T′−t|≤t/32768+2⁻⁴⁶. The small shift costs at most 65535/(2F)<2⁻⁴⁴. F2835 gives |D/F−ct|≤ct/21000+2⁻³⁶ off the cap. The zero tail meets the same bound.
2. On any live interval between write and read of length at most 2²⁰, the computed sum Z=k+r_t−r_i is below 13 for k=n_t−n_i≤12 and r=R/F. No increment can be capped. If L is the true sum of ct on that interval, F2836 gives |Z−L|<1/1500. Earlier caps do not occur in this difference.
3. Let u and v be midpoint errors for the two endpoint phases, each at most 1/4096 in magnitude. Each endpoint ratio of s to the ideal midpoint target is in [63/64,65/64]. The remaining factor exp((u−v+L−Z) log 2) lies in [0.999,1.001]. F2837–F2840 combine these to give |(2^(−k)s_i/s_t)/2^(−L)−1|≤1/30 for each surviving write.

The coefficient bound is independent of the key and value dimension. A read sums signed writes whose innovations also respond to prior reads. Assess that feedback, dropped writes, gate input error, normalization, full decoding quality and actual Akita cost separately.

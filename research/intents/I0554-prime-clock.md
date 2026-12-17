---
id: I0554
from: [I0001, I0268, I0392, I0399, I0417, I0446, I0450, I0472, I0473, I0475, I0482, I0483, I0510, I0512, I0514, I0527, I0537, I0538, I0551, I0552, I0553, F1749, F3197, F3236, F3239, F3240, F3242, F3257, F3293, F3294, F3298, F3300, F3438, F3447, F3448, F3452, F3549, F3712, F3721, O0186, O0196, O0225, O0240, O0246, O0247, O0254, E03621, E03768, E03769, E03782, E03783, E03889, E03890, E03891, E03892, E03893]
keywords: [Gated DeltaNet, innovation, scaled numerator, independent rounding, prime divisor, rate distortion, short product, integer recovery, two digits, feedback, Akita]
---

# Can a rational innovation scale remove the two preliminary range filters?

The [earlier stride](I0514-packed-feedback.md) needed 512 innovation slots and a separately chosen shift to reproduce the original decisions exactly. The [translated banks](I0537-feedback-cover.md) preserve these decisions. An old [prime method](I0482-prime-innovation.md) supplied a preliminary code bound with a different recurrence. Combine these ideas by giving each gate a small numerator multiplier. This is a new inference rule.

## Clock and actual decisions

Use the [25+23 clock](I0512-pair-clock.md), W=9, L=128, B=65536, A=2²³, M=B s, 257≤s≤511. For a gate j/256 choose an integer key radius h, integer multiplier 1≤a≤128 and prime p=B+255C. Choose query prime q=B+127T. Both primes equal 5 modulo 8. Require 0<C,T≤B, q≥2²⁰, D=p/a≥max(2¹⁷,512h²). Use h=0 and H=0 at j=0. Fix this map in the inference rule. For the key H and query Q require ‖H‖≤h and ‖Q‖≤128.

    m = (M h/128) g V − HᵀP⁻
    U = RN(am/p)
    P⁺ = P⁻ + 512 H Uᵀ
    l = QᵀP⁺
    Y = RN(l/q)

The state is 128P/M in gain units and the query result is qY/M in those units. M h/128 is integral. The clock and support stay unchanged. Unlike changing the cutoff, changing q alone has no effect on future states. If the following operation is solely a normalization, compare [eliminating Y](I0446-radius-crossing.md) as a separate arm.

Take ρ positive with ρ²D=A. The interpreted key is ρH/128. The drive is ρhgV/128 and the feedback amount is ρDU/M. Their common squared scaling against an ideal unit direction is β′=512ah²/p≤1. For a fixed j choose h and approximate D*=131072h²/j by p/a. This affects both direction resolution and the size of one feedback step. At a small h there can be room for a large a. Rounding costs at most √(AD)/(2M)≤1/2. Authenticate h,a,p,C and any dependence on the input. A policy using a future outcome to select h would change the statement.

## Integer recovery on both reads

Apply the [exposure and deletion argument](I0483-scaled-window.md) to the interpreted sequence with the rescaled drive and key, unit gate and its assumptions on the gain, norm, lifetime, deletion and clock. Its mathematical bounds are |ρm|,|l|≤6400000·2²⁵. The bound on m has a factor ρ even when the gain of the original data is unchanged. The error allowance and true numerator bound have to hold in causal order for every position. An arbitrary sequence of reported U values need not respect those bounds.

Because ρD≥2²⁰, |U|≤204800000. The same limit holds for Y by the q condition. If a≥2 then D≤A so ρ≥1. At a=1 even ρ≥1/2 suffices. Hence |am|,|l|≤128·6400000·2²⁵. For either quotient use two signed sources v,w with code v+6400w. Balanced honest digits exist. The small source bound for this implication comes only from a common weak multiplier on two aligned carrier words of 64 or 128 channels at the same time and head.

With multiplier mass ≤102 and short product bounds ≤137000000, [F3242](../Akita/PackedDivision.lean) gives a recombined bound 6401·137000000. At either prime the largest total lift charge is

    102(128·6400000·2²⁵+2²⁴) + 2²⁴·6401·137000000
    = 17516316119932076032 < 2⁶⁴−59.

This charge does not use any coefficient bound on the multiplier beyond its mass. [F3721](../Akita/FactorDirection.lean) at a single prime recovers the recombined code. Only that code can be used in subsequent equations. The two digits need not be unique. Use [the causal implication](I0483-scaled-window.md) with all U orbits of the current time before any dependent Y orbit. The forces on the root product, coefficient layout, alignment, padding and support remain hypotheses.

## What to count

Biased residuals x+Ci and z+Tk need two virtual low words x,z in [0,B) and a joint alphabet of 256·128 possible pairs i,k, both early signed bytes after centering. [F1749](../Akita/IntervalStride.lean) gives the exact intervals. Check the pair key with its own sufficient bound and the actual class separation. For 128 output channels the two divisions require 384 memberships, 256 short upper inputs and up to 512 signed quotient inputs with this encoding. Price shorter sources, public corrections at real frequencies and the no-Y control. The row-dependent products with a,C and p, gate-to-code map, directions, state proof and downstream normalization all remain. A reduction of one test need not give a faster prover.

[F3734–F3741](../Akita/PrimeClock.lean) and the [axiom audit](../../bench/akita-opening-chain/results/prime-clock/axioms.log) establish the two intervals, effective gate, scaled error and magnitude implications, signed decomposition, weak recomposition and the local division statement. They take the moment and trajectory hypotheses as described above.

[O0256](../observations/O0256-prime-clock.md) shows the wider high-resolution policy improving dense low-gate and two full-gate comparisons against the old finest grid at gain 16. The shortest radii can still win by a large factor on repeated coordinate keys. Study the raw post-write read before choosing a pair of output scales. A live energy bound helped on weak drives but needs a method to certify its inputs cheaply.

[O0259](../observations/O0259-raised-clock.md) establishes numerical room for both narrow codes in a raised group. Its nine-bit alternative supports the wider table used for dense controls.

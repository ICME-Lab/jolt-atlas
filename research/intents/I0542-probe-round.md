---
id: I0542
from: [I0001, I0152, I0154, I0216, I0272, I0289, I0437, I0440, I0443, I0451, I0465, I0466, I0540, I0541, F0534, F0733, F0734, F0738, F1810, F2976, F2977, F2979, F2996, F3001, F3626, F3633, F3642, O0175, O0184, O0214, E03804, E03806, E03809, E03810]
keywords: [one fraction tree, constrained sum, prime subfield, weighted sumcheck, monic cubic, projected leaf, proof communication, virtual FFN]
---

# Which single fraction comparison can save time at the measured occurrence boundary?

The [mixed quadratic](I0437-mixed-poles.md) uses two ordinary poles with a uniform mixture. The [cubic](I0540-cubic-probe.md) keeps the upward denominator in the prime field for honest inputs. Test both against the [shared-pair control](../observations/O0214-quartet-proof.md). Add an intermediate option with one prime coefficient in the quadratic denominator. Use all signed base keys including the constant suffix. The verifier must accept only a correct endpoint over the full quadratic extension.

## One coefficient in the base field

Take a uniform a in E of size q=p². Independently choose t in Fp and set b=t−a. Take the same independent mixture λ in E with numerator (a+λ(b−a)−g)w. Reject zero denominators. For any false fixed weighted histogram with N occurrences and M allowed entries let D=N+M−1. Each pole alone takes at most D passing values. The map (a,t)↦(a,b) is injective. Thus at most D² of the p³ inputs can pass both comparisons. On the rest, at most one λ can give the same mixed sum. This costs at most D²/p³+1/q. Ordinary independent poles in the same mixture cost D²/q²+1/q. For D near 2³² the difference in these allowances matters. For honest base keys the denominator is ab+g(g−t), with a common extension constant. This form preserves cheap initial differences. Include any honest failure in the comparison.

## Projected round

Send both children at the root so their merge determines its ratio. Reduce at the usual full extension challenges. For the cubic P(g)=g³+Ag²+Bg+C and K(g)=g²+ag+b, after fixing both projected fraction siblings choose ρ. Replace the weight w by l=w+ρ(g+A−a). The projected leaf is

    K(g)l + ug + v,    u=ρ(B−b−a(A−a)),   v=ρ(C−b(A−a)).

For a line g+Td,l+Te, the two highest coefficients are

    k₂=d((2g+a)e+dl),     k₃=d²e.

Sum over the suffix with the original equality weights. The previous children give the two endpoints on round one. Otherwise send their difference Δ and recover the endpoints from that difference and the incoming claim S=(1−x)f(0)+xf(1). At a fresh challenge T the new claim is

    S + (T−x)Δ + T(T−1)(k₂+(T+1)k₃).

This handles x=0,1 and does not divide by an equality prefix. On the quadratic path the affine product of [F2979](../Akita/MixedPoles.lean) needs only k₂, the product of input differences. Keep the projection constants on every padding position. At the terminal check the gate and recover both the weight and key. Binding the correct sources remains essential. The first false weighted round costs at most three points of agreement for the cubic and two for the quadratic.

At depth b≥2 with four scalar interior edges, a block of 2ᵇ leaves takes b²+4b+2 extension elements with either quadratic alternative or the shared control. Cubic adds b elements. These counts exclude statements, commitments, range checks and the rest of the reduction.

[F3643–F3650](../Akita/ProbeRound.lean) and [axiom audit](../../bench/akita-opening-chain/results/probe-round/axioms.log). The [comparison plan](../../specs/akita-cubic-probe.md) covers an isolated public stage. It cannot bound the speed of all inference or establish a production security parameter.

The [rotated comparison](../observations/O0251-probe-cost.md) favors the independent mixture when the extra 1/q fits. The constrained pair gives no clear further gain. Return to the cubic if a cheaper high-degree projection removes enough of the leaf cost.

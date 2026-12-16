---
id: I0512
from: [I0001, I0392, I0397, I0399, I0417, I0423, I0424, I0442, I0446, I0477, I0482, I0483, I0484, I0504, I0507, I0508, I0510, I0511, F3009, F3013, F3015, F3016, F3295, F3298, F3436, F3437, F3438, F3440, F3441, F3442, F3443, F3444, F3445, F3446, O0196, O0199, O0221, E03599, E03600, E03601, E03602, E03603, E03606, E03607, E03608, E03609, E03610]
keywords: [Gated DeltaNet, physical units, clock exponent, asymmetric rounding, paired digits, same-step feedback, weak gate, variable alphabet]
---

# How much precision belongs on each side of a dependent pair?

The [symmetric rule](I0511-diagonal-pair.md) used two factors of 256. Its simple key parameterization shortens the cutoff. Keep the [old cutoff](I0482-prime-innovation.md) instead and transfer one or more bits between the two denominators.

## A rectangular rule

Take positive integers a,b,k with B=ab=65536 and bk≤B. The new innovation divisor is Bk. The query divisor is Bb. With unshifted numerators m and s before the write, and diagonal b d, use

    m+C     = B k U + x + a y,    0≤x,z<B
    s+F+bdU = B b Y + y + b z,    0≤y<bk.

Take twice the first bias to be Bk+B−a and twice the second to be Bb+bk−b for the even schedules here. The complete solution is unique for every shift pair. Compute x=(m+C−a(s+F)) mod B. Then U and y are the quotient and remainder of (m+C−x)/a by bk. Finally Y and z are the quotient and remainder of (s+F+bdU−y)/b by B. The intermediate divisions by a,b are exact. At integer inputs each error is bounded by its respective bias. For any evaluation weights p and br on x and z the required read is

    p(m+C−BkU) + r(s+F+bdU−BbY) − (ap+r)y.

Only one early digit y is needed beside the two codes. A field implementation still needs prior bounds on the two codes. Lift the first equation using an independently bounded m, digits and a preliminary bound on U. This already bounds |U| by (|m|+C)/(Bk) before the coupled decoder identifies it. Use this magnitude to bound the second numerator with the known prefix. Lift the second equality, then apply integer uniqueness. See the [original simultaneous lift](I0511-diagonal-pair.md) for a version using both preliminary bounds directly. Changing the divisors changes the room.

## The state units

Write P for the integer matrix accumulated with clock weights 2^(W+nᵢ−nₜ), H for the current integer key, Q for the query and L for the direction scale. Let the row scale be M. The state in the comparison invariant is L P/M, since reading it with H/L gives HᵀP/M. A current term 2^W H U has interpreted update

    (ρ H/L)(ρ Dᵤ U/M),    ρ² Dᵤ=L²2^W.

[F3447–F3448](../Akita/PairClock.lean) check these units. They account for a scaled integer key. An external gate multiplier on the write must be included separately when used. F3449–F3453 give the decoding and projection identities, the error inequality and the half-unit allowance for the next schedule. See the [axioms](../../bench/akita-opening-chain/results/pair-clock/axioms.log).

## Three allocations

- With W=9,L=128,M=65536sₜ choose a=512,b=128,k=2j for each gate j in 1,…,256. Approximate the unit key at radius j by H of norm ≤j. Use m=M(j/128)gV−HᵀP⁻. Then ρ²=64/j and the effective drive multiplier ρ j/128 is √(j/256). Both the transformed key and drive fit. The innovation bias is 65536j+32512 and the query bias is 4194240+128j. They respect the [trajectory allowance](I0510-split-gate.md). For gate zero take H=0, current drive zero and k=2. The first output is necessarily zero. This is the 25+23 allocation, naming the largest powers of two.
- With W=8,L=256 the earlier 24+24 choice takes a=b=256, k=max(1,j). Use H of norm ≤j, M=65536sₜ and current drive multiplier j/256. The interpretation is similar, but the cutoff is earlier.
- With W=9,L=128 keep the original K and write j K U. Take M=2²³sₜ, a=32768,b=2,k=32768. Use m=M gV−KᵀP⁻. This 31+17 allocation keeps a full alphabet for each digit. The drive has its original gain, and the effective gate is j/256. The query Y is much larger. Recheck the next norm and signed response. The small difference from the original prime control also includes changing the old divisor from 2³¹+245 to 2³¹ in the innovation.

The [coordinate replay](../observations/O0222-pair-clock.md) supports keeping the original history and does not settle the accuracy of quantizing a general 128-component direction to radius j. Key formation, the cost of a variable middle alphabet and large output magnitudes remain open.

For the 25+23 schedule [the new cover](I0537-feedback-cover.md) preserves scalar nearest rounding independently. The [dense comparison](../observations/O0246-feedback-cover.md) exposes a second design choice. The same ideal gate allows different key radii and innovation units.

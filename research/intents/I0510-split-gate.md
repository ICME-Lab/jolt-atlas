---
id: I0510
from: [I0001, I0392, I0393, I0397, I0398, I0399, I0401, I0417, I0423, I0424, I0432, I0442, I0467, I0480, I0482, I0483, I0484, I0504, I0507, I0508, I0509, F2656, F2673, F2789, F2866, F3013, F3015, F3016, F3296, F3298, F3299, F3424, F3426, O0132, O0184, O0196, O0199, O0216, O0219, E03424, E03428, E03584, E03591, E03593, E03595, E03596]
keywords: [Gated DeltaNet, write gate, square root, innovation, clock, key direction, variable divisor, coupled rounding, exposure]
---

# Can the write gate remove eight bits from both recurrent divisors?

At one real column, exact feedback satisfies

    x + k β (v − ⟨k,x⟩) = x + h (w − ⟨h,x⟩),   h=√β k, w=√β v.

The [earlier constant-prime construction](I0482-prime-innovation.md) retains an integer gate multiplier on every write. Moving it into the two inputs could give a much shorter remainder. A real identity does not justify treating the two integer procedures as equivalent.

## A candidate with two 24-bit divisors

Take L=128, W=10, A=L²2^W=2²⁴, M=65536s with the previous 257≤s≤511 and clock 2ⁿs. Use a retained cutoff of at most W and apply the expiration conditions at that actual cutoff. At position t write an integer vector H with ‖H‖≤L approximating L√β k, and let c be an approximation to √β in units of 1/65536 with |c|≤1. The product M c is integral. Let Q be the integer query with norm at most L. With gain g and bounded integer |V|≤4096 consider

    P⁻ₜ = Σ_{live i<t} 2^(W+nᵢ−nₜ) Hᵢ Uᵢᵀ
    mₜ = Mₜ cₜ g Vₜ − Hₜᵀ P⁻ₜ
    P⁺ₜ = P⁻ₜ + 2^W Hₜ Uₜᵀ
    lₜ = Qₜᵀ P⁺ₜ.

Form U from m and Y from l. On each read [couple adjacent value channels](I0442-coupled-rounding.md) at b=256, B=65536, D=2²⁴, C=8421248. Then |m−D U|≤C and similarly for Y. Since 2C=16842496≤16842752≤M, the error after multiplying by D/M is at most a half. Pairing permits three interval tests and one early remainder digit per two coordinates, 384 tests and 128 early remainder digits on two reads of 128 channels each. Keeping both codes still costs 256 signed inputs. The previous prime read needed 512 tests and 256 early remainder digits. These figures exclude input formation, all other public data, proofs and opening geometry.

Interpret the state as P/(LM), key as H/L and normalized write as D U/M. The update has weight one. In [F3436–F3439](../Akita/SplitGate.lean), the comparison argument accepts an arbitrary innovation sequence with the stated half-unit error. Under the [expiration, deletion and exposure hypotheses](I0483-scaled-window.md) with 0<M≤2²⁵ it yields |m|,|l|≤6400000·2²⁵ at each time. Adjacent channels can affect the choice of the rounding error. The unit gate charges more exposure at weak writes. For a 4096-step trajectory g=16 meets Tg²≤2²⁰. [Axiom check](../../bench/akita-opening-chain/results/split-gate/axioms.log).

The [block test](I0504-block-filter.md) can give a preliminary bound unrelated to primality. Use the mathematical numerator cap only after identifying the prefix, including the present innovation before an ordinary post-write query. Check the coupled remainder equations in the integers before invoking uniqueness. All untrusted sources must be linked to the early checkpoint. Integer rounding, filter error and the work of representing the larger codes are distinct costs.

## Two choices of divisor

For the innovation alone use a divisor Dᵢ and define η=A/Dᵢ. The effective normalized key is √η H/L, drive √η c V and innovation √η Dᵢ U/M. In the same direction H=cK the effective gate is η c². A scalar nearest division induces error at most √(ADᵢ)/(2M). This is at most a half if Dᵢ≤A. Ensure the effective key remains contractive and the drive stays in range. At a positive 8-bit gate j/256 set h=floor(8√j), c=h/128, Dᵢ=ceil(A h²/(64j)). Taking ‖H‖≤h suffices. A zero gate uses H=c=0 and Dᵢ=A. On a general input the angular error of H needs separate control.

Alternatively keep the unscaled key and use Dᵢ=ceil(256A/j) on positive gates. This can require 32 bits and the same half-unit argument cannot simply be reused. A zero gate suppresses its write. The [matched coordinate test](../observations/O0221-split-gate.md) separates their failures. Small repeated drives favor reducing c further towards β to improve write precision. A different direction of error appears on dense keys.

---
id: I0480
from: [I0001, I0167, I0268, I0270, I0321, I0423, I0436, I0442, I0467, I0470, I0479, F1737, F1749, F2282, F2853, F3013, F3015, F3016, F3017, F3277, O0193, E03406, E03407, E03409, E03410, E03411, E03412, E03413, E03414, E03415]
keywords: [coupled rounding, exact division, guarded pair, shared residual, virtual digit, Gated DeltaNet, common mass, extension tag, difference lattice]
---

# Can adjacent quotients share half a word while keeping independent exact rounding?

For [unrounded V](I0479-value-direction.md) with Q12 V/O and u=32 or 16, mass 2¹⁶ or 2¹⁷ respectively gives D=2⁴⁰. For [the recurrent read](I0423-window-radix.md), D varies between 2³⁹ and 2⁴⁰. An independent three-word proof with one virtual digit takes six range occurrences and four early digits per pair. Aim for five and three. Keep the integer quotient identical on every input, including negative ties.

## Shorten the stride

For channel i let rᵢ=Nᵢ+floor(Dᵢ/2)−Dᵢ oᵢ. Use B=65536 and b=256. Choose a stride Cᵢ and a shift tᵢ with

    0<Cᵢ≤Bb,    B−b ≤ tᵢ ≤ Bb,    Dᵢ = Bb + tᵢ + Cᵢ(B−1).

Bind the three early digits y,h₀,h₁ and make x,z virtual. Each ordinary digit ranges from 0 to B−1. The unmarked equations are

    r₀ = x + b y + C₀ h₀
    r₁ = y + b z + C₁ h₁.

Even the two largest low digits sum to at most (B−1)(1+b)<Bb+tᵢ, so both remainders are canonical. For D=2⁴⁰ use C=16777215, t=65535. The ordinary rows leave holes. Simply using Bb as the high stride instead would allow an overrun and could change the rounding as in [I0442](I0442-coupled-rounding.md).

## Fill the holes without changing the projection

At a publicly marked pair require y=0. Supply bytes a,c and bits e,f. Add Ba+t₀e to the first right side and c+t₁f to the second. The free low words give either x+Ba or c+bz, both covering the entire interval [0,Bb). The optional shift creates [0,Bb+tᵢ). Add Cᵢ hᵢ to cover exactly [0,Dᵢ) by [F1749](../Akita/IntervalStride.lean). Thus any directory is safe. Marking everything gives completeness. This reveals information about remainders, so measure actual public cost and account for an all-marked fallback if required.

For a fixed divisor and known ordinary remainders, try each candidate hᵢ=floor(rᵢ/Cᵢ)−j in [0,B) for j from 0 to floor((B−1)(1+b)/Cᵢ). Write s=r₀−C₀h₀ and v=r₁−C₁h₁. The admissible y are the integers congruent to v modulo b in

    [max(0, floor((s−B)/b)+1, v−b(B−1)), min(B−1, floor(s/b), v)].

A hit supplies x=s−by and z=(v−y)/b. Otherwise mark the pair. At D=2⁴⁰ only four combinations need testing. The [count and reduced-size checks](../observations/O0194-guarded-pair.md) price the holes under uniform inputs. An actual LLM need not give anything close to independent residues.

## Source and terminal order

Decode signed early source words with the known B/2 offsets. Fix the directory, switches, offsets, authenticated model reads, quotient claims, early sources and multiplicities before the range challenge. When candidate y lives in the base field, choose ρ outside that field in the quadratic extension. Add ρ to the y key at every mark. In the dictionary add the single symbol ρ exactly as many times as there are marks. Its factor can be exponentiated separately. By F3282 each marked y is zero and the ordinary keys must use the ordinary dictionary. This requires actual multiset membership or its independent sound reduction. With arbitrary extension-valued y use a fresh tag after fixing the candidate. For a fixed false marked key at most B choices could translate it into the ordinary alphabet. A fixed false ordinary key could equal only one new tag. Include this error in a checkpoint argument.

For endpoint weights p,q on x,z, F3283 gives numerator coefficients p and q/b. The middle coefficient is −bp−q/b. The two high coefficients are −pC₀ and −qC₁/b. Use the same coefficients at marked pairs, subtracting the two public displacements with their respective numerator weights. The y key adds only a public masked constant. With a private row divisor the two switches also select terms in that row projection. Pair adjacent channels inside a row so the adjusted channel weights still separate from position. Include actual early opening geometry and the extra product endpoint. For every reconstructed equation require the appropriate signed lift, for example [F3277](../Akita/ValueDirection.lean) with the canonical states or [I0400](I0400-delta-lift.md) with independent quotient bounds.

## Recurrent application

For D=65536z throughout the interval take C=z−129 and t=z−8323201. These are affine in the checked row value. At W=9, D=2³¹s for s in [256,512]. A tighter choice uses C=32768s+floor(s/2)−257 and t=65279+32768(s mod 2)+floor(s/2). The existing mantissa table can supply one parity column. The two reads at 128 channels save 128 range occurrences and 128 early digits per token and recurrent value head relative to two ordinary three-digit reads. The [old dictionary](I0423-window-radix.md) used smaller alphabets. Include this difference and the cost of the parity column. The number of quotient tests and the chosen history remain unchanged.

[Lean](../Akita/GuardedPair.lean) and the [axiom check](../../bench/akita-opening-chain/results/guarded-pair/axioms.log) cover both interval maps, the two schedules, singleton argument, terminal and fixed-stride collision kernel. A timed proof and a full security argument remain open.

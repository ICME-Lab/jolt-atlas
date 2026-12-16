---
id: I0434
from: [I0001, I0152, I0216, I0218, I0220, I0286, I0327, I0328, I0414, I0425, I0432, I0433, F1468, F1482, F2314, F2315, F2319, F2956, O0072, O0154, E03018, E03019]
keywords: [attention, acceptable accuracy, proof time, paired poles, mass, remainder, public advice, active slots, signed limbs, Akita]
---

# What changes in a verified attention stage at a fixed quality budget?

Keep the integer arithmetic of [g26](../observations/O0154-grid-transfer.md) fixed. Select entire physical groups for the [local mask](I0433-sink-slots.md) on validation data only. Compare full inference and a fixed mixture at the same text and length. A change in later layers' activations is part of the treatment. Run generation separately under the same masks. [Quality eligibility](I0432-quality-time.md), an isolated proof time and the cost of certifying all layers and the output policy answer different questions.

## A public stage

Let Q, K, V and Y be public signed arrays at T=1024. They are the rotated input, key, value and rounded attention output for every head and layer. Declare the head mask, the mapping to physical keys and the exponential table as public model data. Expose index pᵢ and mass Mᵢ per row and a residual hᵢₖ per output coordinate before any random test. Check pᵢ is visible and set mᵢ=Qᵢ·Kₚᵢ. Check 65536≤Mᵢ≤65536 T. Compute the same [odd mass](I0414-mass-grid.md) Dᵢ=Mᵢ+dᵢ and require 0≤hᵢₖ<Dᵢ. Recover a claimed unadjusted numerator

    Aᵢₖ = Dᵢ Yᵢₖ + hᵢₖ − (Dᵢ−1)/2 − dᵢ Vᵢₖ.

The diagonal value uses the physical key head. The test is exact for nearest rounding with an odd positive denominator. With signed 16-bit Q,K, signed V,Y of magnitude at most 2²³ and d<4096, the spread plus 2¹⁷ is below 2³⁹. Both a true and a recovered numerator have magnitude below 2⁵¹. Field equality therefore lifts in characteristic 2⁶⁴−59. Count the disclosed 6 bytes per row and 4 per coordinate, 237633536 bytes in total at 448 heads. These data alone preclude a succinct inference claim at this boundary.

## One frequency commitment

For each live pair use gᵢⱼ=mᵢ−Qᵢ·Kⱼ. Use the public integer table e on [0,2¹⁷). Reject honest traces with larger gaps in this experiment. Apply the [direct-gap argument](I0327-direct-gaps.md) without offsets. Attainment follows from a visible pᵢ, membership establishes maximality. Every maximum and every tie contributes e(0).

Use independent random multilinear row and channel directions a and b with fresh scalars η and u. Pad the row direction to 2¹⁹. Set

    μᵢⱼ = u + aᵢ (η + Σₖ bₖ Vⱼₖ)
    L = u Σᵢ Mᵢ + Σᵢ aᵢ (η Mᵢ + Σₖ bₖ Aᵢₖ).

Then require L=Σₓ Cₓ e(x) for one late histogram Cₓ=Σ_{gᵢⱼ=x} μᵢⱼ. A missing key has nonzero multiplicity below the characteristic, so its projected weight vanishes with probability at most 1/q over u in a field of size q. Otherwise a false mass or numerator makes the projected difference a nonzero polynomial of total degree at most 26. Restrict the row and column variables to Boolean values and vary η at u=0 to recover any entry. A fixed nonzero discrepancy after binding C passes both independent [rational tests](I0286-affine-lookup.md) with probability at most (N+2¹⁷−1)²/q² for N active occurrences. These conditional estimates assume exact reductions and binding. No concrete combined security level follows.

Encode each extension value in the basis 1,τ as eight signed 16-bit words, four per canonical coefficient, subtracting 32768 from each unsigned limb. Give the gap the low 17 bits of H and the limb the high three bits. With s=(2¹⁶,2³²,τ), λᵢ=sᵢ/(1+sᵢ), P=∏ᵢ(1+sᵢ), the Boolean equality weight of limb j at λ times P is 2^(16·(j mod 4)) τ^⌊j/4⌋. Thus

    Ĉ(r) = P (Ĥ(r,λ) + 32768).

The same expression defines C from arbitrary committed coefficients. Canonical decomposition is for the honest prover. Bind H once before sampling poles z₀,z₁. Batch the two reciprocal columns and the exponential column after checking the two rational roots. Form columns on the Boolean domain before multilinear extension, then use a quadratic product sumcheck and one native opening.

## One shared bottom layer

Use equal-length blocks with separate exposed roots as a memory tradeoff. At each pole fill inactive addresses with (0,z) and active ones with (μ,z−g). Reject poles on the public table and zero root denominators. Only the aggregate ratio sum must match the table at each pole. The vacancy represents a zero contribution. The difference of denominators between copies is Δ=z₁−z₀ everywhere and numerators agree.

Apply the [two-point descent](I0216-two-points.md) to the two roots of each block and stop at the parents of leaf pairs. Write t for the surviving copy coordinate. For the merge (a,b),(c,d) ↦ (ad+bc,bd), interpolation between the two parents equals the merge of the interpolated children plus (0,t(1−t)Δ²). That correction is constant over addresses, including the empty corner. Subtract it from both retained parent endpoints. Resume the last weighted reduction once with pole z₀+tΔ and no copy axis. A verifier evaluates the numerator and gap with prefix sums over visible intervals and with explicit relocated diagonals. The denominator is always the projected pole minus the gap read. Include only live slots in the u term.

Time the public input binding, advice construction, projection, histogram, commitment, tree, table, opening and replay. Report the advice, reductions and PCS lengths separately. Compare the same timing boundaries with the same catalog and thread count. An isolated success leaves model linkage, privacy, compressed rounding advice, generation length effects and the [whole proof](I0001-goal.md) open.

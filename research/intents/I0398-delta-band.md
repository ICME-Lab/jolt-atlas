---
id: I0398
from: [I0149, I0154, I0170, I0267, I0363, I0365, I0392, I0393, I0394, I0395, I0397, F0692, F0946, F2659, F2661, F2666, E02784, E02786]
keywords: [Gated DeltaNet, interval, sliding window, rank-one update, projection, virtual carry, Akita]
---

# How much of the integer state history can disappear?

The [integer block](I0397-delta-energy.md) needs two matrix reads per time. Give each time t an authenticated lower endpoint ℓₜ with 0≤ℓₜ≤t. For now center all matrices by removing their separately known initial contributions. Take any field-valued key factors Xᵢ and vector updates Uᵢ. Define

    Mₜ⁻ = Σ_{ℓₜ≤i<t} Xᵢ Uᵢᵀ,   Mₜ⁺ = Mₜ⁻ + Xₜ Uₜᵀ.

## Read both sides of the diagonal

Bind the integer data and apply independent value weights u and row weights on the disjoint union of the two reads and any final rows. Combine the key directions, scales and row weights into vectors Aₜ and Bₜ for the two sides. Then

    Σₜ (Aₜᵀ Mₜ⁻ u + Bₜᵀ Mₜ⁺ u) = Σᵢ (Uᵢᵀ u) Xᵢᵀ Hᵢ,
    Hᵢ = Bᵢ + Σ_{t : ℓₜ≤i<t} (Aₜ+Bₜ).

For a constant initial matrix M₀ add (Σₜ (Aₜ+Bₜ))ᵀ M₀ u, with the sum taken over both vectors. Add any terminal row weight vector to the last B. For no writes the terminal matrix is just the input. A final read of a window is insufficient as a cache if future expiration requires knowing which writes leave. Bind the surviving groups or reconstruct them from the history.

For I0397 use ℓ=0, X=K and let E and F denote the two signed division errors in numerator units, defined by numerator = divisor × quotient + error. The two vector targets with the initial matrix included are

    bₜ dₜ Kₜᵀ Mₜ⁻ = bₜ B L² Vₜᵀ − J dₜ L² Uₜᵀ − Eₜᵀ,
    dₜ Qₜᵀ Mₜ⁺ = B L² Yₜᵀ + Fₜᵀ.

Here B without a time index is the scalar grid. A boundary quotient and residue give a third target for d M⁺. Check −Z≤2E<Z for each positive divisor Z, or use [the signed high digit](I0267-shared-divisor.md) after translating the interval. All projected discrepancies are fixed before the two masks. The [Q10 rank-one count](I0170-reciprocals.md) gives at most 2/|F| for a single nonzero stack in this test with independent uniform masks. Integer lift, all ranges, relative timing of challenges, other sumchecks and binding are separate.

## Read the carry without its own opening

Use a sumcheck over time and key for the right side. At a terminal point with time weights w and key weights z, put P(t)=Σ_{i<t} wᵢ. F2681 gives

    Σᵢ wᵢ zᵀ Hᵢ = Σₜ zᵀ (wₜ Bₜ + (P(t)−P(ℓₜ))(Aₜ+Bₜ)).

For ℓ=0 all prefix weights are public. For varying ℓ, a product weight on time reduces the new read to evaluating the public prefix on authenticated bits. Each first differing bit contributes its lower branch weight if the endpoint bit is one, times the weight of the matching high bits and the total over unrestricted low bits. This may raise degree. The endpoint rule needs its own check.

A linear traversal computes the honest carries with prefix sums and a scatter at the moving endpoints. The dominant arithmetic for this part is proportional to T times the sum of the two head widths. Per write, the inner policy needs U,Y and their range data, plus scalars. It has no K by V matrix commitment per token and no late feedback vector θ. It can still pay matrix costs at every block boundary. At width 128 a boundary every Lᵦ positions contributes 16384/Lᵦ coordinates per token and head per boundary array. This term alone equals the 128 updates when Lᵦ=128. Establish a useful block length or find a way to avoid this cost before assuming a large saving.

See [F2678–F2681](../Akita/DeltaBand.lean) and [axiom inspection](../../bench/akita-opening-chain/results/delta-band/axioms.log).

---
id: I0399
from: [I0149, I0155, I0267, I0392, I0393, I0396, I0397, I0398, F2674, F2676, F2678, F2679, F2680, F2681, E02786, E02787, E02788, E02789]
keywords: [Gated DeltaNet, forget gate, log decay, integer clock, sliding window, truncation, dyadic coefficient, Akita]
---

# Can a finite clock window avoid every in-sequence matrix rebase?

Consider a second candidate integer policy. This time expire old writes on each value head according to its own cumulative log decay. [FlashQLA](https://arxiv.org/html/2611.32039v1) uses accumulated log decay to truncate boundary preparation, including a new rollout from zero. [DASC](https://arxiv.org/html/2608.30386v1) studies which state checkpoints to retain. Here every surviving update keeps the feedback from its original context. Expiration is part of a function whose output is to be verified exactly. Neither serving result gives the error of this function.

## An integer decoder with no matrix quotient

Start at zero. Let nₜ be a nondecreasing sequence of nonnegative integers, H≤sₜ≤2H with positive integer H and pₜ=2^nₜ sₜ nondecreasing. For a window width W retain i≤t exactly when nᵢ+W≥nₜ. Let ℓₜ be the earliest such i. Equal exponents stay together. If all old writes expire, ℓₜ=t. Use integer vectors K,Q with physical units 1/L, and V,U,Y with the same value units. Put β=b/J. With nearest division and ties upward use

    Dₜ = 2^W sₜ,   Cₜ = L² Dₜ,
    Nₜ⁻ = Σ_{ℓₜ≤i<t} 2^(W+nᵢ−nₜ) sᵢ Kᵢ Uᵢᵀ,
    Uₜ = RN(bₜ (Cₜ Vₜ − Kₜᵀ Nₜ⁻)/(J Cₜ)),
    Nₜ⁺ = Nₜ⁻ + Dₜ Kₜ Uₜᵀ,   Yₜ = RN(Qₜᵀ Nₜ⁺/Cₜ).

Interpret row and column outputs consistently per value channel. The physical pre-write matrix in value units is Nₜ⁻/(L Dₜ). The same scale applies after writing. No matrix entry is rounded. Replacing the clock, rounding or normalization of a released model by this policy would require an independent quality decision. Exact zero decay can split the stream or use an increment greater than W, which expires the whole old history.

One clock construction sums nonnegative integer log₂ decrements from a specified gate function with grid F. Use quotient n and remainder f on division by F. A small monotone table supplies s=RN(H·2^(f/F)), including 2H if reached. The ideal unrounded clock divided by p differs from one by at most 1/(2H). This compares identical grid decrements. Deriving those decrements from preactivations and certifying the table, increments and cumulative sums remain separate obligations. No bound on the absolute exponential magnitude is needed in the following proof.

## Integer meaning, field evaluation and stability

- Authenticate a nondecreasing n and ℓₜ≤t. Read n at ℓₜ and at ℓₜ−1 if nonempty. Require nₜ≤n_{ℓₜ}+W and the strict reverse inequality for the predecessor. F2682–F2683 give exactly the interval. Budget the private gathers, integer comparisons and monotonicity checks.
- In an odd-characteristic field set Xᵢ=2^nᵢ sᵢ Kᵢ and multiply both read directions by 2^W/2^nₜ in [the band reduction](I0398-delta-band.md). F2684 equates each surviving coefficient to its small integer counterpart even if several huge powers coincide modulo the characteristic. Test all comparisons on the integers. From pre-bound exponent bits, each power is a product of factors 1+(2^(2^j)−1)bitⱼ and inverses use inverted constants. These products and the public prefix read on endpoint bits still need reductions.
- For one value channel define Aₕ=Σ_{i<h} pᵢ (Kᵢ/L) Uᵢ. Then Nₜ⁻/(L Dₜ)=(Aₜ−A_{ℓₜ})/pₜ by F2686. When ℓₜ>0 the second term is at most 2^(−W) times the norm of A_{ℓₜ}/p_{ℓₜ−1} by F2685. This is useful for an induction on the first incorrect quotient. Merely summing all possible untrusted updates can exceed a field modulus.
- Logical continuation needs the pending groups. A prover may use the old committed updates and a proved clock or keep a summary per surviving exponent, at most W+1 groups. This can take more live inference memory than one ordinary recurrent state. A scalar proof projection alone is insufficient to resume inference. Exact numerator arithmetic, query scaling, initial cache, convolution and authentication of all sources remain explicit costs.

See [F2682–F2686](../Akita/DeltaClock.lean) and [axiom inspection](../../bench/akita-opening-chain/results/delta-clock/axioms.log).

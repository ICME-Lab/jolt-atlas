---
id: I0346
from: [I0001, I0216, I0220, I0266, I0267, I0268, I0272, I0286, I0337, I0345, F0534, F1468, F1964, F1967, F2411, F2412, F2414, F2415, F2416, E02605, E02606, E02609, E02610]
keywords: [weighted lookup, upper bounds, power weights, two points, diagonal entries, one histogram, guard, adaptive table]
---

# How many occurrence arguments are needed for two variable-bound checks?

Use the [complement report](I0345-gap-polynomial.md) with an arbitrary public dictionary D. A field key kᵢ decodes to an integer x(kᵢ) in [0,L] on D. The task is to check kᵢ∈D and x(kᵢ)≤mᵢ for all N live entries. In a raw range check D is a consecutive set of distinct integer representatives. A typed table can instead have an unrelated key and return a bounded label. In both cases another independently authenticated source specifies mᵢ in [0,K].

## One matrix with two prescribed entries

Bind the input data, caps, masks and early report h. Sample independent r₀,r₁. Fix the full matrix of weighted totals with rows corresponding to fₗ(k)=rₗ^(L−x(k)) and columns corresponding to

    r₀^mᵢ,   r₁^mᵢ,   1.

The first two diagonal entries equal R(r₀) and R(r₁) from the same early report. Only four cross entries remain free. If report evaluations are carried as deferred claims, bind them as well before projecting, then include their authentication. The four other entries may depend arbitrarily on both powers.

After that binding, take independent field elements t and λ. The [one affine histogram](I0286-affine-lookup.md) uses a single occurrence of kᵢ with numerator

    r₀^mᵢ + t r₁^mᵢ + λ.

Bind the histogram of those weights on D using Akita. Both powers, the entire matrix and the histogram must precede the two fresh poles. Check both projected function rows and both rational identities. A fixed incorrect comparison with valid keys requires either both generating-function tests to agree by chance or an affine projection or pole failure. For a missing key the independent unit suffices even when the power weights vanish.

## Conditional loss

For q field elements and N below the characteristic, [F2417–F2420](../Akita/PowerLookup.lean) give

    (L+K)²/q² + 1/q + (N+|D|−1)²/q².

[F2421](../Akita/PowerLookup.lean) gives a conditional ceiling of 2/q at q=(2⁶⁴−59)², N≤2³⁶ and L,K,|D|≤2²⁸. The bound is for exact scalar checks. It excludes authentication of the row digits, their challenge powers, the report and the late histogram, the reductions, polynomial commitments, retries and transcript conversion. The protocol requires the same fixed mᵢ and kᵢ during both power tests and later verification of their endpoints. It cannot use the fresh pole as either power point.

The critical accounting change for a row repeated across channels is that the numerator is constant on those channels. Reading it at arbitrary weights only needs their sum per row. Price the two power evaluations and the variable-bound check against [the two-key interval stride](I0268-interval-stride.md). A fraction reduction and a scalar product reduction of equal length have different costs.

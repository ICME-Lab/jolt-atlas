---
id: I0351
from: [I0001, I0167, I0175, I0208, I0211, I0216, I0256, I0266, I0322, I0350, F0878, F0885, F0887, F1468, F2285, F2441, F2442, F2444, E02621, E02622, E02623]
keywords: [binary histogram, count proof, automatic bitness, random dummy, mass equation, repeated keys, signed Akita source, GKR]
---

# Do arbitrary input digits give the right counts?

At a digit position i write aᵢ for a table key, wᵢ for its public nonnegative integer weight and cᵢ for its submitted field digit. Let D=Σ wᵢ and fix the N≤D occurrences kⱼ. A complete binary layout uses wᵢ=2^b for a bit index b, with enough bits to encode the largest honest count at each key. Use [the random dummy](I0350-dummy-product.md) in

    (z−u)^(D−N) ∏ⱼ (z−kⱼ) = ∏ᵢ [z−u + cᵢ (u−aᵢ)]^wᵢ.

Equal weights can be grouped in one product and the resulting root raised to that weight. The prover need not expand the copies. Bind all sources and the layout first. Use two independent trials and the same original sources. The extra public power can be evaluated by repeated squaring. Zeros need no exceptional rule.

## Exact implications

The projected pairs of [F2445–F2450](../Akita/DummyDigits.lean) have a second coordinate of 0 for a real key and 1 for a dummy. Hence every positive-weight digit is Boolean. Filtering the second coordinate for zero recovers the multiset of real keys, with precisely wᵢ copies of aᵢ for every accepted cᵢ=1. Its cardinality is the true N as a natural number. This also proves completeness from correctly represented counts. The only capacity equality assumed is the public count of all digit slots with repetitions, including dummies. No honest count total is trusted.

The conditional failure bound D²/q² applies to all these implications at once. A table with aliased keys determines the aggregate multiplicity of each key. For a canonical per-row decomposition require distinct row keys and a unique mixed-radix representation. The root checks must use the true table and occurrence expressions. GKR reductions, random mixing, commitment security and Fiat–Shamir still need their own accounting.

## Why timing of the tag matters

If u is fixed before cᵢ, any aᵢ≠u allows cᵢ=(u−k)/(u−aᵢ) to simulate a missing k at every z. [F2451](../Akita/DummyDigits.lean) gives this exact identity. With two fresh u values the differences between table copies involve private digits. The public last-level correction of [I0216](I0216-two-points.md) applies directly on the occurrence side only.

Compared to [I0256](I0256-binary-trace.md), this removes the separate bit and total tests under the larger degree budget. It retains an early signed digit at every position and both table product reductions. These two remaining costs can dominate a large range table.

---
id: I0363
from: [I0001, I0149, I0150, I0154, I0266, I0284, I0304, I0327, I0328, I0338, I0361, I0362, F0690, F0691, F0692, F1802, F1942, F2374, E02656, E02657, E02660, E02661, E02664]
keywords: [causal attention, triangular matrix, coefficient bands, carry, sumcheck, reversed powers, grouped query attention, Akita]
---

# Can a triangular attention read end on two unmodified time axes?

A projected score term has the form Σᵢⱼ Aᵢⱼ Xᵢ Yⱼ. Take X and Y to include the separable public weights on Q and K. Sum over channels, heads, slots and panels as required. For the moment let A be a on the lower triangle and b elsewhere. Include ties or exclude them, independently for each panel. The [transpose approach](I0284-physical-keys.md) reduces the number of scalar products to the physical key domain. It leaves a read with a prefix or suffix mask on one side. Can we reduce the order relation first without such a read and without storing all cross terms for a [future response](I0362-quadratic-state.md)?

## One round

Split each time axis into k consecutive equal blocks. For suffix positions r,s write Lᵣₛ for the bit saying that the row suffix wins, with the chosen rule for ties. U=1−L entrywise. Form

    X(t) = Σᵢ tⁱ Xᵢ,    Y(t) = Σⱼ t^(k−1−j) Yⱼ,
    H(t) = X(t)ᵀ (tL + U) Y(t).

Add all panel polynomials before sending the message. A pair occurs at exponent k−1+i−j+Lᵣₛ. It reaches k exactly when the original row wins in lexicographic order. Thus H has degree at most 2k−1 and the old target is

    a Σ_{e≥k} hₑ + b Σ_{e<k} hₑ.

With at least one nonzero weight the verifier can infer one coefficient. Bind the remaining 2k−1 coefficients before fresh t. The new claim H(t) uses the same shape with suffix weights (t,1). No division by t, t−1 or an input is needed. If both initial weights vanish this component contributes zero. Unequal lengths may be padded with zero operands at the end.

Repeat until the suffix is a singleton. The tie bit is then public. For a uniform tie convention the last round can omit the suffix multiplier, with degree 2k−2 and threshold k−1 for inclusive order or k for strict order. At any step a fixed false claim becomes true on at most the degree many distinct challenges. For independent uniform field draws the contribution to the interactive error is at most the sum of degrees divided by the field size. This counts neither an outer random combination nor the cost or error of finishing the endpoint claims, binding messages or Fiat–Shamir.

## Honest work and limits

For a binary split write Lᵢⱼ and Uᵢⱼ for the two suffix pairings. The cubic has coefficients

    U₀₁,  L₀₁+U₀₀+U₁₁,  L₀₀+L₁₁+U₁₀,  L₁₀.

For a≠b, H(1) is a product of two totals per channel and panel. Together with the old target it determines the two band sums. The two corners can be computed by strict or inclusive prefix scans on half-length arrays. When a=b the target itself is a rectangular pairing, or one may compute the middle coefficients explicitly. Two input folds follow the draw. The geometric series of the lengths is linear in the original length. This saves a separate transposed prefix query for this term. It can cost additional field work and extra rounds.

For [paired storage](I0149-causal-reads.md) the small lower triangle can use inclusive order. Reverse both coordinates for the other triangle to use strict order. Account separately for the full rectangle, the diagonal tail and any swapped winner. A row offset such as the proposed maximum in [I0327](I0327-direct-gaps.md) does not by itself give a separable mask. A random read on a full triangle with separable weights is the intended use. This round leaves the two time axes at different points in general. It proves neither a single Akita opening nor any reduction in wall time. Further questions are the smallest possible message in this family and the cost at the physical endpoints.

See [F2511–F2515](../Akita/CausalBands.lean) and the [axiom inspection](../../bench/akita-opening-chain/results/causal-bands/axioms.log).

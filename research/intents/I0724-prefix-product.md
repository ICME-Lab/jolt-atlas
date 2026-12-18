---
id: I0724
from: [I0529, I0657, I0693, I0723, F3562, F4503, F4504, F4858, O0378, E05204]
keywords: [implicit prefix, shared challenge, mixed moment, quadratic product, predecessor jump, suffix transpose, wavefront, Q40]
---

# Can a direction use one product even at a jumping predecessor?

For the [two alphabets](I0723-uniform-poles.md) write X=dH−q+A+βV where q=floor(d/2) and A=αC. Each of these arrays is defined before the range draws, even if it is never opened. Both V and the guard lead to one weight λ on V plus a public constant. Use L=λ/β. At the previous denominator a, an integer jump j contributes 2j(X−aH)−aj² to the improvement with public weight g. The improvement may be zero when the old test already gives a strict failure.

Bind all row statistics before the range challenges. Use a random row weight b and an independent common scalar z to check cross+z·norm. Test the following representation against [F4503](../Akita/SwapFold.lean).

    (X+(z−d)H) (L+bH+2gj)
      + L(q−A−zH) + g(2j(d−a−z)H−aj²)
      = λV + bH(X−dH) + bzH² + g(2j(X−aH)−aj²).

No challenge needs to be inverted. The second factor is linear in authenticated H and known arrays. The first factor gives one read of X at a separable point. Fold the axes of time, tile, lane and stage with separate zero padding on the last two high axes. Compute the suffix on the actual chronological order. The sumcheck tuple, every additive correction and its chronological transpose must be verified. Distinct z values separate the two projected statistics. The actual protocol samples one, so account for a random linear combination and require prior binding.

The 4B shape has 365 groups of 512×1024 positions. Materialize the first 19 rounds on 365 groups, then place only the 365 surviving pairs into their padded high axes. This would give one late state read for all 191,365,120 cells and leave the predecessor correction sparse. Include the cost of extending physical directions and bank values through the final trace transpose.

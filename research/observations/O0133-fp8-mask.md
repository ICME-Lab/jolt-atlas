---
id: O0133
from: [I0402, F2698, F2699, F2700, F2701, F2702, E02798, E02799, E02802]
keywords: [E4M3, coefficient envelope, conditional variance, Chernoff, Akita, public feature mask, finite enumeration]
---

# The exact public envelope admits full 128-column products

This [enumeration](../../bench/akita-opening-chain/research/fp8-mask/README.md) concerns [the signed radix-32 layout](../intents/I0402-fp8-mask.md). It uses no model values. The extreme digit mass is 23. Of the [127 magnitudes](../../bench/akita-opening-chain/results/fp8-mask/alphabet.csv), 23 exceed mass 15. All eight local digit shapes in the [histogram](../../bench/akita-opening-chain/results/fp8-mask/support.csv) also matched a separate calculation from the eight absolute forms.

Use p=2⁶⁴−59 and q=p². Before reducing to a field interval, take a uniform 64-bit integer, translate as in I0402 and form the local envelopes. Degrees 3 through 11 have 32⁴ cases, maximum 368, mean below 221.103 and variance below 3792. Each row of [the bounds](../../bench/akita-opening-chain/results/fp8-mask/bounds.csv) incorporates the correction to the law of one base component of a uniform nonzero extension element.

## Two different experiments

| Weight experiment | Upper bound on failure of either component in any degree |
|---|---:|
| Pairwise independent nonzero extension weights with a correction for the projective chart | 0.507989114423 |
| Independent uniform nonzero extension weights | 0.000000006255098787175779 |

These [upper bounds](../../bench/akita-opening-chain/results/fp8-mask/summary.csv) concern a sufficient universal signed 16-bit check. They are not frequencies, PCS soundness errors or measured inference speedups. A failure need not imply overflow on an actual row.

For the first experiment take α and seven odds rᵢ independently uniform in the extension's multiplicative group. The 128 products α∏ rᵢ^bitᵢ are pairwise independent. For a pair differing at one or more bits, fix all odds except one differing bit. The two remaining random choices biject to the two outputs. Conditioning on all rᵢ≠−1 costs at most ((q−1)/(q−2))⁷. Dividing each factor by 1+rᵢ gives the ordinary equality weights up to one common scalar. A standard uniform multilinear point can also contain zero or one, outside this chart. Use an explicit fallback there. The second experiment is stronger and generally unavailable for product weights.

For either component before projective conditioning, the distance to the raw digit law is at most 59/2⁶⁴+1/q. Multiply this by the maximum for the mean correction and by its square for a variance correction around the raw mean. With per-symbol bounds μ,v and m=128 apply the one-sided variance inequality

    Pr[Σ Mⱼ≥32768] ≤ mv / (mv + (32768−mμ)²).

For the independent experiment, bound the same probability by E[r^M]^m/r^32768 on the raw law for a rational r>1. Multiply by (2⁶⁴q/(p(q−1)))^m. Sum the degree bounds and charge both components. Repeat the same degree law for every row sharing the public vector, without a union over rows. Multiple different masks need separate accounting.

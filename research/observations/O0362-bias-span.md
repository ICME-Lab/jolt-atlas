---
id: O0362
from: [I0306, I0410, I0679, F4668, F4677, F4678, F4679, F4680, F4681, F4682, E04785, E04786, E04789]
keywords: [digit window, exact enumeration, radix 24, sixteen positions, public multiplier, zero correction]
---

# Static zero corrections with mass concentrated in the highest place

Run `python3 -B analysis/transfer/bias_span.py` from the research directory. [The finite calculation](../analysis/transfer/bias_span.py) uses exact integer arithmetic. Fix three weight places, fourteen independent multiplier digits in [−12,11], signed output interval [−32768,32767], radix B=24 and output modulus p=2⁶⁴−59. Put all 2849 weight units in place two. Vary the signed sum S from −2849 to 2849 in steps of two. This is a family of admissibility tests and has no frequency interpretation for any model.

At each of the fourteen higher output places the allowable correction is a=(S−9)/2 through a+8. The low two places can contribute every integer between −819200 and 819175. Writing G=(24¹⁴−1)/23, the recomposed integer must have the form

    y + 576 (aG + D) = k p,

where y lies in that low interval and D has fourteen digits in [0,8]. For each possible k, convert the interval for y to one for D. Count the digit strings in the interval with two radix prefix counts. Short lengths one through three are independently checked by full enumeration.

| Admissible high strings | Signed sums |
|---:|---:|
| 0 | 2831 |
| 81 | 2 |
| 135 | 2 |
| 243 | 4 |
| 324 | 2 |
| 405 | 9 |

Counts refer to distinct high strings, without multiplying by the number of low representations. For S=11, k ranges from 29 to 257. There is no solution. [Lean checks this example](../Akita/BiasLimit.lean) independently. At prefix lengths n=6,8,10,15 the prefix is between (24ⁿ−576)/23−819200 and 9(24ⁿ−576)/23+819175. This places it inside [0,24ⁿ), where it must equal the residue of kp. F4680 proves that no allowed k passes all four tests.

The first two positions were given all available signed values, even though a particular implementation may force some zeros. The opposite limitation is that the top multiplier may use fewer than 24 values in a specific field encoding. A narrower alphabet can admit more biases. See [the construction and its scope](../intents/I0679-bias-window.md).

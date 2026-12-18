---
id: O0368
from: [I0684, I0695, I0696, F4894, F4895, F4897, F4902, F4904, F4907, F4917, F4920, O0367, E04917, E04920, E04921, E04922]
keywords: [short fraction, signed half ties, dense boundaries, direction lookup, ratio normalization, synthetic addresses]
---

# How many bits did the two fixed tables take?

Run `python3 -B analysis/transfer/near_ratio.py` from the research directory. This [signed integer check](../analysis/transfer/near_ratio.py) uses the same nearest operation and ratio solver as [O0367](O0367-shift-cell.md).

For 1≤H≤4, 1≤D≤17, 1≤N≤8D and 1≤b≤2H+1 take the nearest a to bN/D, ties up. Keep a>0 and (2H+1)|bN−aD|<D. For each |h|≤H check every integer |X|≤38 against direct rounding of DX/N. The joint and doubled tests both agreed at all 4,891,194 positions in 63,522 cells, with 267,226 accepted. The short comparison hit 34,580 endpoints, including 10,180 with nonzero error. At equality in the error guard there is a counterexample. For H=1, N=4, D=3, a=b=1 and X=−2 the true answer −1 fails the short test.

## Widths on the same 512 rows

Choose the least b passing the strict test at the given H. Price a direction table of length n and a residual interval of length k as ⌈log₂ n⌉+⌈log₂ k⌉ per position. This counts address capacity, with no allowance for the number of outputs, padding, field operations, a choice of H, public totals or actual communication. Report the lower of the two middle values.

| Cap | b min / middle / max | Joint core bits min / middle / max | Total bits for either mode min / middle / max | Total sum of per-row widths |
|---:|---:|---:|---:|---:|
| 8192 | 44 / 6226 / 16151 | 35 / 43 / 44 | 51 / 59 / 60 | 29836 |
| 511 | 1 / 407 / 1007 | 30 / 39 / 40 | 41 / 50 / 51 | 25253 |

The second line takes the smallest cap of the form 2ᵏ−1 covering the observed magnitudes, limited by 8192. This gave 511 everywhere. No true or short tie occurred. The signed version spent one extra bit on the residual and saved one on the address. At H=8192 the numerator was odd in 334 rows, allowing a plain core and a plain direction. The table compares the two unmodified formulas. A tightened cap must be authenticated and may require a fallback for scales below one. The earlier ordinary shifted method used 47 address bits plus a row directory and different scalar information.

## Signed controls

All three paired controls of O0367 use a=760356800, b=1, E=0 and 46 total bits in either mode at H=8192. The first has 1024 exact ties. The other two have none.

For the same a, take h=(8191,127,15,5,2) on the first five positions, X=ah there and add ±(1,−2) to the last two of those inputs. On the remaining 1019 positions alternate X=±a/2. The positive perturbation gives E=2 and h=0 on the tail, and the negative gives E=−2 and h=±1 there. Both rows have 1019 short ties, no true tie and 46 bits in either mode. Endpoint frequency for one comparison does not predict it for the other.

The independent unit axis, negative axis at −2⁴⁴, flat row at −2⁴⁴ and repeated pair (511,513) give (a,b) of (1,8192), (2³¹,1), (2³⁶,1) and (2,1) respectively. These tests do not estimate a model distribution, quality or device performance.

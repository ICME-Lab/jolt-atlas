---
id: O0371
from: [I0657, I0695, I0697, I0698, I0699, I0700, I0701, F5024, F5043, F5045, F5053, F5059, F5062, O0367, O0368, O0369, O0370, E04979, E04980]
keywords: [fixed returns, common dictionary, affine probes, exact determinants, signed rows, octal decoding, synthetic controls]
---

# Two addresses in one eight-function dictionary

Run `python3 -B analysis/transfer/octal_reader.py` from the research directory. The [integer check](../analysis/transfer/octal_reader.py) takes the [517 rows](O0370-address-window.md), the [six-coordinate obstruction](../intents/I0700-common-radices.md) and the nine axes below. It uses the first successful denominator of order 16383, the least allowed m and the public shifts constructed from the signed digit bounds. It reuses the earlier digit encoder and evaluates the new affine form separately for the upper source and the direction.

| Test | Result |
|---|---:|
| Original pairs recovered | 539648 / 539648 |
| Lower / upper endpoint copies used | 2043 / 1019 |
| Exact modular totals recovered | 527 / 527 |
| Uniform random triples, seed 5062 | 539648 |
| Random triples with absolute direction below 8192 | 49832 |
| Extreme triples across 3288 public plans | 1012704 |

Check the two signed comparisons, integrality and independent digit arithmetic on every read. On random triples strictly inside the radius, additionally check direct rounding at the original ratio. The radius itself needs the actual totals for the equivalence in [F5053](../Akita/OctalPacket.lean). The extreme tests take 1096 extra public scale pairs from O0370 with all three error signs, 11 first addresses, 14 second addresses and both virtual low endpoints. The smallest slack in the span test there was 16387. The six-coordinate obstruction had slack 25803.

## Exact probe matrices

Set B=760000000 and use one source coordinate (Bb+v)8192/b, with all others zero. All returned h have first component 8192. Write (b,v) for the plan with a=Bb+v and E=0. Form one row per plan by reading b·top−a·dir, fixing the other word at zero, and subtracting the value at zero. Include the address itself as an extra row. Use the two lists

- U takes (8,1), (64,1), (512,1), (4096,1).
- W takes (1,1), (1,2), (1,3), (2,1), (16,1).

| Rows after the address | Probes | Absolute determinant |
|---|---|---:|
| U | 1,8,64,512,4096 | 2³⁰ |
| W | 1,2,4,8,65520,65528 | 2²² |
| Last three of U and all of W | 1,2,4,8,64,512,4096,65520,65528 | 2⁴⁹ |

The script uses fraction-free elimination and checks that the determinants are units modulo 2⁶⁴−59. These are tests of the specified readers on their whole address domains. The axis witnesses need very few distinct addresses to encode their own entries. The probes concern arbitrary inputs to each decoder, including addresses that do not occur in the witness. No trained model, throughput or authenticated lookup is measured.

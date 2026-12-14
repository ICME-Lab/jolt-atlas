---
id: I0073
from: [I0004, I0013, I0020, I0024, I0035, I0038, I0052, I0067, I0071, F0119]
keywords: [Boolean digits, one-hot encoding, Qwen3, SiLU, lookup addresses, sumcheck, 4-bit LUT]
---

# How often do we need to expand a 4-bit integer into 16 choices?

Choose the encoding of a 4-bit value according to the required reads. Four Boolean variables suffice for numbers used only for rounding remainders, nonnegativity of differences, or high digit widths. Retain 16 choices for addresses reading sigmoid or exponential tables with arbitrary coefficients. Both approaches end with Akita opening a table of small coefficients at 1 point.

## Qwen3 classification

For [28 layers with 1,024 tokens](../../bench/akita-opening-chain/results/qwen3-v16-schedule-sweep/layers.csv), we checked bench/qwen3_segment_input.py as used at generation time in Git revision 23c8aaf08. The exponential applies to each head's causal triangle and SiLU to intermediate width 3,072. The Q10 sigmoid table has 32,769 entries and 4 digits. Include 1 zero after the last nonzero exponential entry. Shifts 15 and 16 give lengths 1,633 and 3,264, both requiring 3 digits.

| Type | Address rows per layer |
|---|---:|
| Exponential | 3 × 16 × 1,024 × 1,025 / 2 = 25,190,400 |
| SiLU | 4 × 3,072 × 1,024 = 12,582,912 |
| Total | 37,773,312 |

Total row counts are 529,029,136 for each of 18 layers and 537,425,936 for each of 10 layers. Numeric rows account for 13,839,131,072 of 14,896,783,808 rows, or 92.90%. Even the largest layer has 499,652,624 numeric rows. These fit in 15 tables of 2²⁵ rows each, while addresses need 2 tables of 2²⁵ and 2²³ rows. This breakdown applies to this version of the inference relation. A separate 128-token inference circuit needs its own counts.

## What to prove

In the [Lean correspondence](../Akita/BitCells.lean), 4 Boolean values correspond bijectively to 16 keys, and checking public width b is equivalent to zeroing bit positions at or above b. Padding has width 0. The numeric linear read is Σⱼ 2ʲ yⱼ and requires no check that each row sums to 1. For arbitrary lookups, impose Booleanity and a sum of 1 per active row. Omitting this allows multiple table values to be added.

Let D be the set of all forbidden cells. If all cells are Boolean and |D| is smaller than the characteristic, Σᵢ∈D yᵢ = 0 alone forces every forbidden position to zero. This fails when the number of ones equals the characteristic. In practice commit to Y = −y, which fits Akita's signed 1-bit convention. For each table use public linear coefficients L, a random point τ and coefficients β, γ to check the following sum.

```
Σᵢ Yᵢ (Lᵢ + γ 1_D(i) + β eq(τ,i) (Yᵢ+1))
```

Include in L the sign-reversed numeric or lookup reads and a mixture of the required row sums. Fix the target and table first. Beware of the [counterexample for fixed mixing](I0070-mixed-rows.md). The degree per variable is 3. For numeric tables only rows remain after the low 2 rounds. We can use the same kind of row buffer as in the [current 4 rounds](../../bench/akita-opening-chain/src/segment/selector.rs). Another option places 4 numbers together in 16 cells, though separate tables are simpler when they preserve the read structure.

This classification also applies to nonnumeric data with linear reads. Conversely, if a number later serves for arbitrary table reads, reassess the degree and any extra openings required.

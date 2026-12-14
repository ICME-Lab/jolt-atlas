---
id: I0062
from: [I0010, I0013, I0022, I0024, I0037, I0052, I0056, I0060, F0005, F0047, F0069]
keywords: [one-hot selectors, negacyclic shifts, subring orbits, Qwen3, Shout, Akita, lookup]
---

# What changes if we place one-hot choices in positions reached by Akita shifts?

The [actual Qwen3 selector table](../../bench/akita-opening-chain/src/segment/selector.rs) has 16 positions for each 4-bit digit. Even if many rows choose the same value, each group has at most 1 nonzero entry. The [v16 configuration](../../bench/akita-opening-chain/results/qwen3-v16-schedule-1024.log) allocates 17 tables, each holding 2²⁵ groups. In the first stage of all 4 variants in the [configuration itself](../../bench/akita-opening-chain/results/qwen3-v16-schedule-1024.akita), the ring degree is D = 1,024, the number of positions per block P = 2,048, the block count B = 256, the challenge dimension s = 128, and the number of terms of absolute value 1 is 31. We consider only the responses for these selector tables.

## Proposed layout

For U = X⁸, negacyclic shifts move only among the 128 positions whose coefficient indices have the same remainder modulo 8. Number the 64 groups of each ring by 8g + u with g and u from 0 to 7 and choice a from 0 to 15.

- The [current layout](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-cpu-backend/src/sources/onehot/decompose_fold.rs) uses index 128g + 16u + a. If everyone selects the same value, all 64 entries concentrate in one residue class.
- The proposal uses index 128g + 8a + u. Each residue class u contains 8 groups of 16 choices. Regardless of the value distribution, at most 8 inputs per block can contribute to a given output coefficient. The numbers of block and matrix positions stay unchanged.
- Swap the order of the 4 choice bits and the 3 group index bits. Apply the same axis swap to the multilinear evaluation point. Retain the original Shout checks on selection, addresses, Booleanity, permitted choices, and a total of 1. Treat all-zero padding separately.

Another option moves 4 bits into the block index. The nonzero count across all blocks is still at most 2,048, but the bound of 8 per block no longer applies. Start with the layout confined to each ring.

## What actually changes

[Theorem K.5 of the Akita paper](https://opencryptology.org/2026/1983/text) already gives a probability bound for one-hot inputs. The [public implementation's calculation](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-params/src/sis/onehot_source.rs) uses the maximum D/K entries present in one ring in the usual layout. Here we place every choice of a row within reach of the subring shifts so that a single output sees at most s/K entries. The [layout and coefficient theorems](../Akita/Selector.lean) prove this permutation is bijective and that remapping the evaluation point retrieves the same value.

The [existing sparse implementation](https://layerzero-labs.github.io/akita/how/optimizations.html) already holds one index per group. We need no additional stored indices, monomials added to the inner commitment, or random signs. The new formula changes how indices map to monomial positions in commitments, partial evaluations, and responses alike. Keeping the assumption of 16 consecutive positions would introduce inconsistencies. Bind the logical one-hot checks and physical layout to the same model and schedule.

## Full-size comparison

The [measurements](../../bench/akita-opening-chain/results/qwen3-selector-orbit.csv) use integer arithmetic for 1 table with D = 1,024, P = 2,048, B = 256. Tests with 1 position use a representative position because all positions are identical. Each test uses the same randomness for both layouts. Ranges give the minimum and maximum over all coefficients in all draws. Failures count draws with any coefficient unrepresentable in 3 radix-8 digits.

| Input | Draws | Current range | Failures | New range | Failures |
|---|---:|---:|---:|---:|---:|
| Qwen3 rounding residuals | 4 | [−130,137] | 0 | [−113,111] | 0 |
| All rows select 0 | 8 | [−140,158] | 0 | [−71,66] | 0 |
| Uniform 4-bit values | 2 | [−112,104] | 0 | [−111,107] | 0 |
| 0 or 1 | 8 | [−203,206] | 0 | [−111,118] | 0 |
| 0 or 8 | 8 | [−283,284] | 7 | [−113,113] | 0 |

For 0 or 8, the low 3 choice bits coincide. A total of 128 coefficients exceeded 3 digits in the current layout. The original 4 digits sufficed in every test. The new layout sometimes increases the sum of squares, so these results alone cannot justify changing the squared norm bound.

## Reproduction conditions

- Using the [existing 1,024-token example from I0058](I0058-token.md), we arranged rounding residuals in the following order. We took 24 bits from the first Q14 input normalization, 10 bits each from the Q/K/V projections, and 24 bits each from Q/K head normalization. For each operation, starting at the low 4 bits, we grouped equal digit positions in row-major order and used the first 2²⁵ of 37,748,736 digits. SHA-256 at 1 byte per digit was `0f10c5b9cf926d1b9669d30fd39d469a96252156fdfeeaceccb2da6eb6ef2e33`. We did not reproduce the implementation's shard order.
- Synthetic inputs used 64-bit modular arithmetic starting at 83952833 with update 6364136223846793005 x + 1. We took the top 4 bits or the single highest bit after each update. The 0 or 8 test shifted that bit left by 3 places.
- For each draw, we generated 256 values with Python's random.Random(3410061).getrandbits(129). The high 98 bits gave the colex rank of the set of 31 positions and the low 31 bits gave negative signs in ascending position order. Adding 128 to each position with a negative sign and encoding 8 draws as bytes gave SHA-256 `83cafc3c62957f25b16cf8d6feaa8b96e886e98cdf49e76d6e782dbee8f47c54`.
- We computed negacyclic sums from the input side and checked all 1,024 coefficients independently from the output side for the first, middle, and last positions. Numbering table bits i from the low end, we set each point component to 13723491 + 1234567 i modulo 2³² − 99. partial_check tests agreement of permuted multilinear evaluations. This check runs no cryptographic opening proof.

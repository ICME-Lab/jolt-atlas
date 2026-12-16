---
id: O0162
from: [I0435, I0436, F2966, F2974, E03032, E03034, E03035, E03044]
keywords: [signed layout, native Akita schedule, common mass, virtual remainder, predecessor table, source digits, root witness]
---

# One padded source needs fewer digits and a larger first witness

At T=1024 the early words of [I0436](../intents/I0436-virtual-mass.md) occupy 28 whole output planes and most of a shift plane. Compare six signed 16-bit precommitments, each followed by one 20-variable frequency polynomial. Use the [pinned native planner and catalog check](../../bench/akita-opening-chain/research/common-layout/README.md). Count every group's own length. The width 29 candidate uses virtual slacks. The width 30 candidate could store two extra half planes. Doubling the output remainder words for a 40-bit final rounding with 28 probability bits motivates the larger candidates.

| Early variables × polynomials | Early slots | Total source digits | Root elements | Estimated payload bytes |
|---|---:|---:|---:|---:|
| 25 × 1 | 33554432 | 35651584 | 9408512 | 78994 |
| 20 × 29 | 30408704 | 61865984 | 7719936 | 78728 |
| 21 × 15 | 31457280 | 63963136 | 7832576 | 78728 |
| 20 × 30 | 31457280 | 63963136 | 7832576 | 78728 |
| 26 × 1 | 67108864 | 135266304 | 11203584 | 78994 |
| 20 × 58 | 60817408 | 122683392 | 10844160 | 78994 |

The [catalogs](../../bench/akita-opening-chain/results/common-layout/profiles.csv) all include two 256-byte commitments on the paired path. The first packed shape has one inner digit per early input compared with two in the exact 29-plane layout. Its source has 42.4% fewer digits, but its first witness is 21.9% larger. At 26 variables the packed candidate loses its one-digit advantage. Select 25 × 1 for a live reduction. Time, extra proof messages and native proof length still require measurement.

For the registered Q20 table with g26, [integer enumeration](../../bench/akita-opening-chain/results/common-layout/steps.csv) gives 1911(f−e−1)≤e on all 131072 addresses. The next coefficient fails at gap 139 with e=975051 and f=975562. At 1024 keys the sum of the two virtual slacks is at most 1571, so 11 bits suffice. Keeping the shared 16-bit range permits a common test with the output words. The conditional total variation bound 2083/1048576 refers to one row at supplied integer scores. It does not predict correctness on generated answers.

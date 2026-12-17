---
id: O0298
from: [I0594, F3975, F3977, F3978, O0056, O0297, E04215, E04218]
keywords: [Keccak, cyclic parity, CUDA, H100, Fiat-Shamir, Akita, Qwen3-0.6B, strict checking]
---

# Changing column parity saved 148 ms on a complete 1,001-target response

The author and native library share the warp permutation. [The patch](../../qwen3-proof/device/round-work.patch) uses three cyclic shuffles in place of two masked reductions. Keep the original XOR sponge and overwrite duplex, input order, challenge rejection, nonce search and messages. The [live-lane argument](../Akita/StateParity.lean) allows the seven unused lanes to differ. It presumes full-warp participation and the same lane-local operations on the live words.

[The worker](../../bench/akita-opening-chain/research/qwen3-device/h100.py) built two [binaries](../../bench/akita-opening-chain/results/qwen3-device/run60/machine.json) on one H100 80 GB under CUDA 13.2, using a cached native archive for the subgroup control. For the control pass the prepared `duplex.cuh` from `cc80729a4` to [pack.py](../../bench/akita-opening-chain/research/qwen3-device/pack.py) as `--grouped=PATH`. Fresh processes ran the public 1,001-target greedy request with split counters. The middle process interleaved other requests as in [the strict trial](O0297-strict-response.md). These are per-phase [medians in ms](../../bench/akita-opening-chain/results/qwen3-device/run60/replay.csv) over warm replays. Component medians need not sum to the whole.

| Phase | Grouped before, 4 | Cyclic, 3 | Grouped after, 4 |
|---|---:|---:|---:|
| Lead graph | 152.802 | 152.591 | 152.896 |
| Range | 219.935 | 165.498 | 219.988 |
| Lookup | 228.797 | 189.028 | 228.808 |
| Trace | 66.525 | 64.589 | 66.534 |
| Native openings | 147.979 | 107.961 | 148.083 |
| Entire request | 863.115 | 714.796 | 863.794 |

The 151-target sampled request took 260.525 ms with cyclic parity and 345.658 ms with subgroup reductions. This is a complete request on two fixed histories. [The isolated 512-permutation measurement](O0056-cyclic-parity.md) did not predict the end-to-end ratio.

Each [unique packet](../../bench/akita-opening-chain/results/qwen3-device/run60/verified.csv) matched the release bytes. The worker retained the first occurrence of each history and required matching SHA-256 before dropping a duplicate. In particular `pre-0` is the retained fresh proof. All three fresh replays by the cyclic author matched its digest. The [strict checks](../../bench/akita-opening-chain/results/qwen3-device/run60/strict.csv), [negative controls](../../bench/akita-opening-chain/results/qwen3-device/run60/reader.csv) and [device rejections](../../bench/akita-opening-chain/results/qwen3-device/run60/rejected.csv) were unchanged. This comparison changes no inference choice and establishes no security or task-quality bound.

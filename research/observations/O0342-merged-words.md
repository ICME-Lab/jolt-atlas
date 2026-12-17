---
id: O0342
from: [I0001, I0613, I0626, I0634, I0635, F4311, F4312, F4313, F4314, F4316, F4317, F4318, F4319, F4320, F4321, F4322, F4323, F4324, F4325, F4326, F4327, F4328, F4329, O0312, O0334, O0340, O0341, E04535, E04536, E04537, E04539, E04546, E04547, E04548, E04549]
keywords: [Qwen3-0.6B, H100, virtual interval, vocabulary, two alphabets, count columns, GPU proof, exact top twenty, Fiat-Shamir]
---

# The marked low word brings the 1,001-prediction packet below one million bytes

[Run 81](../../bench/akita-opening-chain/results/qwen3-row-cost/run81/summary.csv) compares the direct [Gate cover](O0340-gate-cover.md) in family l against [the joint count table](../intents/I0635-merged-words.md) in family n. Preserve the same 24-token prompt, 1,001 supplied greedy targets, Q10 once24 arithmetic and stopping check. In n the 149 virtual output tiles have a separate 18-bit low word and non-base mark at public padded heights of at least 256. Short cases retain the old equations in fresh domains.

| Profile | Family | Raw B | H100 median ms | Predictions/s | Separate reader median ms |
|---|---|---:|---:|---:|---:|
| Vectors | l | 1,115,704 | 661.64 | 1,512.9 | 226.62 |
| Vectors | n | 980,455 | 670.73 | 1,492.4 | 222.04 |
| Original | l | 1,115,769 | 660.67 | 1,515.1 | 220.88 |
| Original | n | 980,553 | 670.11 | 1,493.8 | 218.51 |
| Pair | l | 1,741,702 | 1,191.79 | 839.9 | 440.48 |
| Pair | n | 1,611,132 | 1,210.18 | 827.1 | 451.21 |

## Matched measurement

Each [warm GPU replay](../../bench/akita-opening-chain/results/qwen3-row-cost/run81/replays.csv) times upload, CUDA graph execution, full inference and proving, both Fiat–Shamir paths when paired, all three Akita openings, packing, return and completion. Exclude preparation, capture, persistent storage and verification. Drop the first two per block. Reverse vector order with seven retained per arm per block. The ranges over 14 runs are 660.27–665.17 and 670.08–671.59 ms. Use five original and three paired samples per arm. Reservation peaks are 31,218,204,672 and 31,488,737,280 bytes. Vectors save 135,249 bytes (12.12%) at a cost of 9.09 ms.

In the [GPU phase medians](../../bench/akita-opening-chain/results/qwen3-row-cost/run81/phases.csv), range work goes from 160.49 to 168.94 ms. Lead work rises from 129.82 to 131.12 and trace reduction from 38.44 to 39.46. Exact score work falls from 0.82 to 0.38. These are separate medians. The expensive weighted lookup still takes about 188 ms. The [three-worker M3 Pro reader](../../bench/akita-opening-chain/results/qwen3-row-cost/run81/reader-replays.csv) ran after loading registration with two low-priority local model screens in progress. Discard one sample per order, retain eight per vector family, four per other profile. Vector reader ranges overlap at 218.42–240.05 and 217.82–228.34 ms. Do not conclude a verifier speedup.

The [H100 80 GB HBM3](../../bench/akita-opening-chain/results/qwen3-row-cost/run81/machine.json) used CUDA 13.2 and driver 595.112.07. Over [62 preparations](../../bench/akita-opening-chain/results/qwen3-row-cost/run81/setup.csv) the 50 GB US-CA-2 volume supplied 1,545,601,024 bytes of weights at median 1.764 GB/s (0.635–1.848). This includes repeated reads. Median load time was 4.105 s and captures ranged from 0.022 to 0.130 s.

## What changed

[Byte accounting](../../bench/akita-opening-chain/results/qwen3-row-cost/run81/wide-layout.csv) agrees with the [prior estimate](O0341-wide-words.md) after adjusting only native lengths. On the long vector the old list has 157,898 bytes and the new one 17,739. Exact edges fall from 12,057 to 1,949. Add nine u32 high-key slots once and 4,800 application bytes per lane, then 74 bytes for native changes on this vector. The n packet is 349,884 shared, 406,112 application and 224,459 native bytes. It is 94.97% smaller than [the original 19,481,675-byte vector](O0319-row-cost.md) across leases. [Offline transport](../../bench/akita-opening-chain/results/qwen3-row-cost/run81/transport.csv) reconstructs all 36 digests. Plain Zstandard costs 874,634 bytes for the n vector and the split codec costs 881,730. This separate trusted-sample experiment is outside measured GPU proving.

For the paired 151-target ordered-twenty request the packet falls from 1,239,531 to 1,074,654 bytes. For 1,024 ordered-twenty targets it falls from 4,294,997 to 2,177,458. At 257 sources and eight predictions the larger table increases the packet by 8,128 bytes. The constant history saves just 4,155. No length or throughput guarantee follows for other histories.

## Verification and limits

[Independent verification](../../bench/akita-opening-chain/results/qwen3-row-cost/run81/checked.csv) accepted all 36 distinct packets at seven heights and rejected 147 negative checks. The device returned no packet for 13 malformed inputs. The [23 freshly generated inconsistencies](../../bench/akita-opening-chain/results/qwen3-row-cost/run81/inconsistent.csv) include changing and recounting a live or padded upper bit before commitment. Both pass the table product and fail on the terminal. All l digests agree with run 80. Retained parents and separate folds on the 129-source case reproduced identical n digests under other histogram choices.

The [n schedule](../../bench/akita-opening-chain/results/qwen3-row-cost/run81/challenges.csv) adds 32 draws, 34 elements and 33 counted calls on the vector. At full height the [conditional ledger](../../bench/akita-opening-chain/results/qwen3-row-cost/run81/prices.csv) retains a peak of 10 units and the summed application price changes from 113.93517 to 113.92695 bits under [the same assumptions](O0312-work-factor.md). The isolated fixed-input count comparison remains below 2⁻¹⁵⁹ in the stated field model. These are distinct conditional quantities. Neither proves a complete bit rating, concrete Fiat–Shamir reduction, opening security or correct compilation. The kit discloses intermediate data. It demonstrates the registered integer policy, with no new BF16 quality claim.

See [wide.md](../../bench/akita-opening-chain/research/qwen3-row-cost/wide.md) for standalone verification and [the reproduction commands](../../bench/akita-opening-chain/research/qwen3-row-cost/README.md).

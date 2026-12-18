---
id: O0393
from: [I0098, I0181, I0736, I0737, I0334, O0389, O0391, O0392, E05283, E05285, E05286]
keywords: [long context, Qwen3-4B-Instruct-2507, H100, causal attention, global shift, adjacent masses, row error, teacher forcing]
---

# Rolling score panels preserve all shorter prefixes through 16384 positions

[Run 103](../../bench/akita-opening-chain/results/qwen3-4b/run103/summary.csv) on one H100 80GB HBM3 uses the registered 4B weights. Alternate the 1024 executed history and space IDs, including prompt templates, up to sixteen times without restarting attention. These are repeated teacher-forced blocks. The input is useful for a causal and arithmetic stress test. Its increasingly predictable continuation is a poor proxy for open-ended performance.

The [forward diagnostic](../../bench/akita-opening-chain/research/qwen3-4b/long.cu) computes all rotated Q, K and V for a layer. A 1024-row query panel uses all preceding panels plus the causal subset of its own panel. The binary search has one row shift, the deficit goes to just the query's own key and all partial AVs accumulate before the output projection. The [extended phases](../../bench/akita-opening-chain/research/qwen3-4b/long_setup.py) agree with every original phase. The 32768-unit profile has its own states throughout the network. It reduces the following multiplier from 64 to 8. The proof registration still uses 4096.

## Full rows

TV is half the absolute distance summed across a row against normalized real exponentials of that run's own integer scores. Means weight each row equally. Zero shares weight each causal pair equally and count sites where both the current and preceding labels vanish.

| Positions | Mean TV at 4096 / 32768 | Max TV at 4096 / 32768 | Both zero % at 4096 / 32768 | Live arena GiB |
|---:|---:|---:|---:|---:|
| 1024 | 0.011318 / 0.001910 | 0.04435 / 0.00542 | 70.88 / 42.17 | 13.46 |
| 4096 | 0.026085 / 0.005605 | 0.15934 / 0.02125 | 88.66 / 68.97 | 14.63 |
| 8192 | 0.039097 / 0.009410 | 0.31632 / 0.04066 | 92.89 / 77.47 | 16.20 |
| 16384 | 0.054665 / 0.014824 | 0.47682 / 0.08224 | 95.78 / 84.87 | 19.36 |

The largest gap is 115700 and the largest predecessor slack is 37. No row has all its mass in the deficit. The [leader comparison](../../bench/akita-opening-chain/results/qwen3-4b/run103/agreements.csv) differs at 13 and 19 of the first two panels' 1000 internal response positions, then coincides for every repeated panel. The supplied bodies came from the first rule. Agreement with them does not measure accuracy relative to BF16. More units reduce the measured error and also reduce the opportunity to omit zero labels. An omission would require a proof.

## Physical scope

The common reservation is 23 GiB for the arena and 32.57 GiB used on device including that reservation. The high-water marks above include the audit states for panel one and a full vocabulary matrix. Only one query panel of scores is live. At 16384 positions it uses 4 GiB. Retaining every causal gap at 17 bits would take 306 GiB. Proving the whole input still requires a strategy for the rest of the trace, the commitments and the weighted checks.

Single diagnostic runs at 4096 units take 191, 843, 2505 and 14878 ms. The timed path includes two extra double-precision exponential evaluations per causal site, reductions, audit writes, a single full-logit readout and no proof generation. It excludes the initial expansion of the vocabulary matrix. Attention including diagnostics accounts for 13295 ms of the last run. Separate the cost of the shift search from the diagnostics before ranking designs.

## Independent checks

[Replay](../../bench/akita-opening-chain/research/qwen3-4b/long_check.py) checks the 36 first-panel state digests against run 89 for each original-mass length and the complete 1024 final-row dump against run 102. Within each mass it checks all overlapping leaders, first-panel state digests and [panel summaries](../../bench/akita-opening-chain/results/qwen3-4b/run103/panels.csv). Direct real exponentials on every eighth last-query head give a [maximum absolute TV discrepancy](../../bench/akita-opening-chain/results/qwen3-4b/run103/checks.csv) below 5.2e−15. To replay, unpack rows.tar.xz beside a copy of long.log, decompress the run 102 history dump there as 1024-4096.rows, and supply the directory with the two encoded inputs as the third argument.

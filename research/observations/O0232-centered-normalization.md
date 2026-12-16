---
id: O0232
from: [I0001, I0147, I0168, I0192, I0432, I0507, I0513, I0516, I0517, F3410, F3424, F3429, F3473, F3474, F3476, F3477, F3478, F3479, F3480, O0227, O0230, O0231, E03646, E03647, E03648, E03649, E03650, E03651]
keywords: [Akita, Qwen3-0.6B, normalization proof, time-first sumcheck, signed group, high scatter, conditional quality, two-pole products]
---

# Complete normalization on four original Q10 trajectories

Use the [independently packed inputs](O0230-lane-permutation.md). The author computes all outputs anew from X. A separate reader checks an externally fixed digest covering gains, rule, length, packed directory, schedule and one native signed group. Both original arms match the same expected commitment. The third proves a distinct integer procedure on the same archived X. All rows of all 57 stages are included. The experiment proves a relation between committed arrays. The state updates, checkpoint, attention and vocabulary prediction are outside this statement.

Legacy checks signed lows and highs plus two original remainder labels. Centered retains the same original arithmetic, with two labels and one projected signed bound on all recomposed X,Y. Single uses the same projection, the [rank switch](../intents/I0513-bounded-scale.md) and one displaced label. The old and switched outputs on one stage do not propagate to any later input in this proof comparison. The [r20 quality test](O0231-scale-history.md) uses propagation and a separate control. The following ratios do not measure quality-adjusted inference speed.

## Local timings

On an Apple M3 Pro, Rust 1.99.1 release, macOS, four Rayon workers, one BLAS thread and reduced scheduling priority, rotate each mode into each of three positions once per input. Use separate processes. Report medians of three intervals, with warm seconds including preparation, signed commitment, binary response where applicable, both product poles, time and channel checks, rebasing and opening. Setup, public inputs and disk operations are separate. RSS is maximum resident bytes in GiB over the complete author process. The packet excludes public gains, directory, expected digest and trusted setup.

| Input | Real positions | Rule | Author s | Reader ms | RSS GiB | Packet bytes |
|---|---:|---|---:|---:|---:|---:|
| p54 | 54 | Legacy | 0.783 | 15.8 | 0.80 | 389305 |
| | | Centered | 0.685 | 17.8 | 0.77 | 414425 |
| | | Single | 0.552 | 16.5 | 0.61 | 424785 |
| p216 | 216 | Legacy | 2.112 | 18.0 | 2.45 | 479892 |
| | | Centered | 1.692 | 20.4 | 1.98 | 602061 |
| | | Single | 1.628 | 22.6 | 1.87 | 615023 |
| p1001 | 1024 | Legacy | 7.749 | 24.6 | 9.38 | 834601 |
| | | Centered | 5.929 | 36.9 | 6.49 | 954582 |
| | | Single | 4.678 | 46.1 | 6.36 | 967355 |
| wiki23 | 1024 | Legacy | 7.764 | 24.5 | 9.39 | 834662 |
| | | Centered | 5.944 | 37.0 | 6.50 | 954569 |
| | | Single | 4.693 | 46.0 | 6.36 | 977743 |

On p1001 the centered-to-legacy paired author ratio ranges from 0.7501 to 0.7674 and the single-to-legacy ratio from 0.5905 to 0.6052. The product alone costs 3.535, 1.697 and 0.830 seconds. The common time and channel computation still takes 1.69–1.71 seconds. On p216 the single commitment is slower than centered even though there are fewer source columns. Charge the actual signed schedule in each case.

## Controls and scope

All 36 supplied statements verified. No natural overflow occurred. The largest observed absolute response was 12205380 against 67108863 allowed. Repeating the same fixed transcript does not sample a fresh support. In the [controls](../../bench/akita-opening-chain/results/centered-normalization/checks.csv), 55 changed reader inputs and nine fresh inconsistent reductions failed. Two forced overflows went to direct proofs and independent readers of the same respective statements. Actual reader time increases with the challenge matrix and threshold checks. There is no claim of total protocol security or zero knowledge.

See the [driver](../../bench/akita-opening-chain/research/centered-normalization/README.md), [raw trials](../../bench/akita-opening-chain/results/centered-normalization/trials.csv), [stage medians](../../bench/akita-opening-chain/results/centered-normalization/summary.csv) and [registration](../../bench/akita-opening-chain/results/centered-normalization/registered.csv). The earlier [full-request control](O0072-direct-bins.md) uses different claims and already compresses side data. Local timings from this session do not establish an ordering against that run or a speedup on other hardware.

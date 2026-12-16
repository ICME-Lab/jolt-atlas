---
id: O0146
from: [I0001, I0310, I0392, I0399, I0401, I0406, I0408, I0410, I0417, I0418, I0419, I0420, F2731, F2732, F2813, F2814, F2817, F2818, F2821, F2822, F2823, F2824, F2825, F2826, O0132, O0134, O0135, O0141, E02903, E02904, E02905, E02906, E02907, E02909, E02910, E02912, E02913, E02914, E02915, E02916]
keywords: [Qwen3.5-9B, Qwen4-35B-A3B, BF16, Gated DeltaNet, reset, gate weights, Q10, Q12, clock precision, group normalization, Akita]
---

# Seven Qwen4 decay projections permit a local read on the proposed Q10 clock

Use [bounded reads](../../bench/akita-opening-chain/research/qwen-gates/README.md) of the original [9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) and [35B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) checkpoints. The [manifest](../../bench/akita-opening-chain/results/qwen-gates/slices.csv) totals 12804608 and 8377600 tensor bytes. The observations are about actual weights and specified calculations on them. No released low-precision model, full layer, prompt, generation or timing measurement enters this study.

## Gate heterogeneity

| Measurement | 9B | 35B |
|---|---:|---:|
| Recurrent value heads | 768 | 960 |
| Minimum log₂ decrement at zero input | 0.00004867 | 0.000000276 |
| Median | 0.048058 | 0.048049 |
| Maximum | 11.5721 | 148.1693 |
| Zero ticks at 8 fractional bits | 110 | 183 |
| Zero ticks at 12 fractional bits | 2 | 19 |
| Zero ticks at 16 fractional bits | 0 | 4 |
| Zero ticks at 20 fractional bits | 0 | 1 |
| Zero Q10 rows of the decay projection | 0 | 7 |
| Maximum effective Q/K gains | 2.33594 / 2.92188 | 2.05469 / 3.01563 |

These rates at a=b=0 illustrate why rounding each decrement independently can remove persistent forgetting. The write gate would still be 1/2. No inference is made about how often actual preactivations lie in these intervals. See [per-head thresholds](../../bench/akita-opening-chain/results/qwen-gates/heads.csv). The Q/K maxima concern the full or sparse attention layers and are far below the 96.5 K gain in the smaller Qwen3 experiment.

## A branch justified by the registered bytes

The [reset test](../intents/I0420-gate-reset.md) applies in zero-based Qwen4 layer 0 to value heads 1, 9, 10 and 17, in layer 1 to head 6 and in layer 10 to heads 3 and 13. The [28 integer stream tests](../../bench/akita-opening-chain/results/qwen-gates/reset.csv) have largest scaled energy 0.730674 or less against the unit bound. All seven satisfy the rate condition and have an exactly zero a row when rounded directly to Q10. At Q12 six of these rows still vanish.

For this integer rule at W=12 every earlier contribution is expired at those heads. Use one same-position query-key product multiplied by the write gate and value. The output gate, local convolution, normalization and projection still matter. No 9B head met the same sufficient test. The real-arithmetic effect of discarding only incoming state from these seven heads is separately bounded at identical inputs and gates. With the [measured peak output gain](../../bench/akita-opening-chain/results/qwen-gates/output.csv) 1.0859375 in the three affected layers the per-head Euclidean error is at most 1085.9375·V/(2³²−1) immediately before the output projection under the hypotheses in I0420. V bounds each incoming value coordinate. This is neither an end-to-end quality claim nor a guarantee that the exact floating implementation resets. Seven of 960 heads alone give limited scope for a speedup.

## Keeping actual gate weights in range

From [the pooled grids](../../bench/akita-opening-chain/results/qwen-gates/grids.csv), Q10 to Q12 reduces relative Frobenius error on a and b respectively from 0.01486 and 0.02173 to 0.00380 and 0.00562 on 9B. The corresponding 35B values are 0.00994 and 0.01246 to 0.00243 and 0.00314. These losses do not weight input directions.

Apply the [same signed response test](../intents/I0410-mass-axes.md) as in [O0135](O0135-digit-budget.md) to a padded stack of a and b projections. At radix 24 and Q12 use 256 weights per group. Contiguous columns exceed 32767 in 113 of 32768 groups on 9B and 155 of 16384 groups on 35B. Replacing the common axes with the five layer bits, role bit and two high column bits reduces the peaks from 36879 and 36443 to 22131 and 29258 with no changed code. At Q10 two places at radix 20 and 512 weights per group also work on both, with peaks 23145 and 31667 under different masks.

All [seven candidate masks](../../bench/akita-opening-chain/results/qwen-gates/masks.csv) at radix 20 and Q12 leave at least one 35B violation. At radix 24 and Q13 the best leaves six. These are failures of the particular masks. The 9B panel includes eight zero layers and the 35B panel includes two. None of these tests measures the price of reaching a single common read, proving the recurrent arithmetic or integrating other projections.

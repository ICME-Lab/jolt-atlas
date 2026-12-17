---
id: O0332
from: [I0392, I0609, I0623, I0624, F4121, F4156, F4253, F4254, F4261, O0318, O0321, O0331, E04461, E04462, E04464]
keywords: [Qwen3.5-0.8B, trained attention, Gated DeltaNet, value quantization, saturation, per-head scale, expiration, first layer, RMS error]
---

# A few clipped values outweigh the shorter memory in the first recurrent layer

Use the [pinned sources](../../bench/akita-opening-chain/results/qwen35-transfer/trained-sources.csv), [complete table](O0321-tied-scale.md) and the [reference recurrence](https://github.com/huggingface/transformers/blob/6829bfa6a398c5c0cfab26a4f652586c2a2641c2/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L475-L536). Add 21,088,288 bytes of weights and the tokenizer. Use text only and zero initial states, with all 16 heads of width 128 in layer zero. Input RMSNorm, projections, four-tap causal convolution with SiLU, L2 normalization, gates, learned multiplier, output projection and residual addition use float64 on the checkpoint weights. The reference is a sequential floating calculation, without BF16 operator rounding. No model Python is executed.

Each history has 1024 unpadded positions. Decode the public 0.6B request, ignoring special tokens, and re-encode using the pinned 0.8B tokenizer. Fit on its first 1024 of 1045 tokens. Test on Japanese arithmetic, Python code and repetition of an eleven-token English sentence. They have 29, 32 and 11 distinct IDs respectively. Keep the same projections and input residual in each comparison. The [source](../../bench/akita-opening-chain/research/qwen35-transfer/trained.py) defines the literal histories and rounding. Input digests and per-case counts are in the [summary](../../bench/akita-opening-chain/results/qwen35-transfer/trained-summary.csv).

## Which change matters?

Accumulate round-half-up increments in units of 2⁻³² of a base-two exponent. Use the prior 16-bit midpoint mantissa table, the gate rounded to 1/256 and the retuned prime policy. Take gain 16, V rounded to multiples of 2⁻ᵇ with code cap ±4096 and [the three windows](O0331-key-window.md) with R=896. The read stabilizer uses effective gain 16·2ᵇ/1024. The [fixed policies](../../bench/akita-opening-chain/results/qwen35-transfer/trained-policy.csv) minimize each head's post-gate squared error on the first input. The joint choice takes Q9 for head 8 and Q10 elsewhere. It takes W=9 for head 3, W=7 for 14 and W=5 elsewhere.

Pool squared norms before dividing over the other 3072 positions. Output and residual use the same error vector after output projection. Only their reference denominators differ. The post-gate column is absolute RMS before output projection.

| Value and lifetime | Clipped of 6,291,456 | Post-gate | Output relative | Residual relative |
|---|---:|---:|---:|---:|
| Q10, 9 | 3214 | 0.006270 | 6.190% | 6.495% |
| Q10, 7 | 3214 | 0.006231 | 6.142% | 6.444% |
| Q9, 9 | 0 | 0.002765 | 3.579% | 3.755% |
| Q9, 5 | 0 | 0.002660 | 3.481% | 3.652% |
| Q9, fitted window | 0 | 0.002648 | 3.468% | 3.639% |
| Q8, fitted window | 0 | 0.005258 | 6.903% | 7.243% |
| Joint assignment | 180 | 0.001430 | 1.863% | 1.955% |

Change one component at a time. At Q10 and W=9, replacing the gate, rounding V without a cap, replacing the clock, clipping, expiration, integer direction and recurrence, then Q11 output contribute successive RMS differences of 0.000046, 0.001306, 0.000015, 0.006076, 0.000016, 0.000864 and 0.000067 after gating. These differences can cancel or reinforce. At Q9, moving from W=9 to W=5 increases the isolated expiration discrepancy from 0.000016 to 0.000337 while reducing the combined integer discrepancy from 0.000874 to 0.000273. Across all four histories the largest absolute value in head 3 was only 0.83, yet rounding V alone accounts for a post-gate RMS change of 0.00466 in that head at Q10.

## Checks and limits

The [576 cases](../../bench/akita-opening-chain/results/qwen35-transfer/trained-heads.csv) include samples checked against explicit sums of the realized writes for both reference and quantized clocks, exact integer column checks, safe shifts, quotient reconstruction and the Q11 distance bound. The largest exponent jump was 14. Some heads retain the whole history, while the demo on head 0 traverses 6404 exponents. The largest absolute innovation was 103,669 and the highest read band was 13. These are observations under fixed drives. The assignment still clips on held inputs. There is no acceptance threshold for these layer errors, no validation of downstream language quality and no measurement of proof performance.

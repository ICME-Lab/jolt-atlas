---
id: I0129
from: [I0001, I0031, I0079, I0084, I0089, I0091, I0094, I0096, I0111, I0112, I0124, I0125, I0127, I0128, F0499, F0502]
keywords: [direct witness generation, Q10 activation splitting, Metal Performance Shaders, exact matrix multiplication, trace packing, Akita, prover time]
---

# Generating Akita witnesses directly from one causal inference pass

In [I0127](I0127-long-reply.md) we processed 1,024 positions together after ordinary generation. Trace creation took 37.34 seconds. Improving proving time when simply reading pre-expanded files leaves this cost intact. Here the goal is to measure from the request token sequence and registered model through independently verifiable proof files. Use per-position regeneration only for ordinary inference or as a correctness control.

## Conditions for preserving integer products

We draw on [analysis of Ozaki method splitting](https://arxiv.org/abs/2506.11277), [AWE](https://arxiv.org/abs/2609.24519) and [Sable](https://arxiv.org/abs/2611.14083) for exploiting small inputs. Q10 weights W are already narrow and their Akita registration range is fixed. Keep W intact and use the maximum M over outputs of the sum of absolute weights to split only activations X into signed digits.

    B = 2^b,    (B/2) M ≤ 2^24
    x = d₀ + B d₁ + … + Bᵏ dₖ,    |dᵢ| ≤ B/2

For any row and any partial sum, each digit’s inner product has magnitude at most 2²⁴. Stack digits along rows to obtain all partial products in one matrix multiplication. Reconstruct in integers from the high digits down before rounding to Q10 or Q4. For O and down concatenate 2 and 3 inner tiles respectively. Rounding individual products would change inference.

A separate assumption is that [Metal Performance Shaders](https://developer.apple.com/documentation/metalperformanceshaders/mpsmatrixmultiplication) operations preserve representable integers exactly at every intermediate stage. Check on actual hardware against the original integer reference path and a binary64 floating-point control. Keep this floating-point assumption out of the verifier.

## Where digits are written

Pack each plane of 1,024 digits in place into 3-bit order and write it once in Akita’s reading layout. Pair the top rounding bits into four-valued gate fields. Fill unused gates and padding with the original values. Scan maximum candidates tile by tile and also require the winner’s raw inner product to match a computation with the directly read weight row. Some challenges are initially unknown, so values needed for checks after commitment must still be retained.

## Scope of checks

See [Lean conditions](../Akita/TraceProduct.lean), [inner product shapes and digits for 150 operations per case](../../bench/akita-opening-chain/results/qwen3-fold/trace-products.csv) and the [proving and independent verification log](../../bench/akita-opening-chain/results/qwen3-fold/infer-checks.log). For the long response we computed 112 matrix multiplications across 28 layers and 38 in the final vocabulary projection. Reconstructing partial products yielded 504,409,472 integers. Splitting only activations in the original 606,709,612,544 multiply-adds led to 1,515,853,709,312 executed multiply-adds. Digit widths were 7–10 bits and inputs had 2–4 digits. Include the last 384 vocabulary entries in the decision and exclude padding.

Across 4 cases comprising the long response, 54 positions with 17 predictions, 216 positions with 8 predictions and 1,024 positions with 8 predictions, we compared every prerounding output with an independent double-precision product. Even the worst partial sum for 3,072 terms of signed 30-bit inputs and signed 12-bit weights stays below 2⁵³. All bytes of public intermediates and compressed digits matched the original integer trace. Akita commitments, reductions and openings were also identical. A separate executable without the trace or weights verified each case and rejected changes to column order and evaluation points in both groups. An attempt to prove a short case after first changing a prediction also failed.

Direct generation avoids writing and reading a 2,055,287,536 B intermediate file for the long response. It still needs 1,698,693,120 B for digits used after commitment and 356,594,416 B for public intermediates sent to the verifier. Both trace generation and proving run Attention to reconstruct the integer computation specified by the requester.

## Timing from the token sequence

See [24 execution records](../../bench/akita-opening-chain/results/qwen3-fold/trace-times.csv). Each run used a separate process on an M3 Pro with 4 Rayon threads. We report medians per path and median maximum footprint per run from macOS time -l, with GB=10⁹ B. Measurements include reading weights, checking against the registered commitment, trace generation, proving and writing public files. For the separate path we ran generator and prover sequentially, summing their times and taking the larger peak. Each run checked all public files against known correct outputs and then verified in a separate location containing only those 8 files. Model registration and ordinary response generation are separate.

| Positions / predictions | Path | Creation s | Peak GB | Independent verification s | Verification GB |
|---|---|---:|---:|---:|---:|
| 1,024 / 1,001 | Separate runs | 58.755 | 4.216 | 2.965 | 0.742 |
| Same | Direct | 34.845 | 4.162 | 2.950 | 0.741 |
| Same | [Representative search](I0133-certified-head.md) | 33.350 | 3.921 | 3.005 | 0.727 |
| Same | [Reuse generation records](I0134-decode-max.md) | 32.920 | 3.860 | 3.005 | 0.727 |
| 54 / 17 | Separate runs | 6.350 | 1.708 | 0.210 | 0.132 |
| Same | Direct | 5.165 | 1.712 | 0.210 | 0.134 |

For the long example we ran 4 cycles with each of 4 methods appearing once per execution position. For the short example we alternated the order of 2 methods. In direct generation for the long example the trace alone took 5.853 seconds. The control spent 29.135 seconds on this stage. The difference includes changes to both the computation engine and file I/O. Including the extra 57.273 ms read when using records gives an equivalent 32.977 seconds. Direct generation had the largest effect here. Adding representatives and records to direct generation contributed about 5.4% more.

Even with records, gate rounds totaled 8.173 seconds, 3-bit commitment took 5.025 seconds and numerical digit rounds totaled 3.974 seconds. All openings together took only 1.204 seconds. Some intervals are nested. Vocabulary reduction alone barely reduces verification or public data transfer. This comparison varies conditions on a single machine and cannot serve as a comparison with FlashProve, which uses a different model and infrastructure.

---
id: O0180
from: [I0001, I0100, I0265, I0443, I0444, I0451, I0455, F3103, F3104, F3105, F3106, F3107, F3108, O0173, O0175, E03230, E03232, E03252, E03259]
keywords: [Akita, Qwen3-0.6B, independent verification, signed limbs, projection, delayed reduction, SwiGLU, packet replay]
---

# Two signed halves reduced warm public FFN verification by about fourfold

Use the [128 retained packets](O0175-constant-suffix.md) from 64 complete fixed requests under both modes of the [public v16 FFN check](O0173-swiglu-proof.md). Each covers 28 layers. Verify identical packet and side bytes against the same stage, model and catalog. Only the arithmetic of [matrix projections](../intents/I0455-split-contraction.md) changes. All 256 executions accepted. In the [fixture](../../bench/akita-opening-chain/results/split-contraction/checks.csv) both modes accepted the restored proof, rejected 24 malformed reader inputs each and failed to prove a modified output as expected.

## Reader time

Use independent processes on an Apple M3 Pro with four Rayon workers and single-threaded BLAS, with inference and other research compute paused. Alternate reader order by request with opposite order between modes, reversing mode order every two requests. [Timings](../../bench/akita-opening-chain/results/split-contraction/time.csv) below are means in seconds, except for per-process peak RSS in decimal GB. Use 30000 request-paired bootstrap draws for pointwise 95% intervals on ratios of means. The warm interval excludes reading public data, setup and file I/O.

| Cost | Virtual original → split | Ratio [interval] | Activation original → split | Ratio [interval] |
|---|---:|---:|---:|---:|
| Warm | 0.9473 → 0.2145 | 0.226 [0.223,0.230] | 0.7290 → 0.1784 | 0.245 [0.241,0.249] |
| Process wall | 1.7267 → 0.9908 | 0.574 [0.572,0.576] | 1.5092 → 0.9571 | 0.634 [0.631,0.637] |
| Terminal | 0.8213 → 0.1228 | 0.150 [0.146,0.153] | 0.4111 → 0.0619 | 0.151 [0.147,0.155] |
| Projection | 0.0821 → 0.0482 | 0.587 [0.576,0.595] | 0.1760 → 0.0582 | 0.331 [0.327,0.334] |
| Public read | 0.7616 → 0.7586 | 0.996 [0.990,1.000] | 0.7617 → 0.7600 | 0.998 [0.990,1.004] |
| RSS | 1.1926 → 1.1925 | 1.000 | 1.1948 → 1.1948 | 1.000 |

The split reader reduced both warm and wall time on all 128 pairs. With ordinary first and split first, the [warm ratios](../../bench/akita-opening-chain/results/split-contraction/effects.csv) were 0.229 and 0.224 virtual, 0.241 and 0.248 activation. Public read time now dominates fresh-process verification. Timing remains sensitive to background activity and the local machine.

## What survives a matched optimization

The original warm virtual/activation ratio was 1.299 [1.296,1.303]. It becomes 1.202 [1.183,1.216] when both readers use the split. The residual penalty is about 36 ms, with a wall ratio of 1.035 [1.030,1.039]. Comparing the split virtual reader only against ordinary activation would exaggerate the result.

The calculation targets short signed model and input entries, with separate preconditioning of the longer effective weights. It is independent of packet construction and changes no inference result. This [experiment](../../bench/akita-opening-chain/research/split-contraction/README.md) retains public normalized inputs, outputs and registered integer model data. It supplies no end-to-end inference proof, new model opening, author timing or GPU claim.

---
id: O0201
from: [I0453, I0454, I0459, I0487, I0488, O0170, O0179, O0181, O0200, E03463, E03470, E03471]
keywords: [Qwen3, SwiGLU, calibration, channel selection, polynomial activation, local error, cubic Gate]
---

# One third of the channels on an exploratory split

Use the 64 stored [v16 trajectories](O0170-swiglu-quality.md) and the [request split](../../bench/akita-opening-chain/results/cubic-read/split.csv) in increasing input digest order. Fit on 11442 positions from the first 32 requests. Evaluate on 11514 positions from the remaining requests. All 64 appeared in earlier research. Evaluate layers 0, 4, 8, 12, 16, 20, 22 and 27 independently with unchanged input states. Each model chooses its own n of 3072 channels per layer by increasing fit squared activation error times Down column squared norm. Apply the original Down matrix to the held activation differences.

The [pooled ratio](../../bench/akita-opening-chain/results/cubic-read/summary.csv) is the norm of the unrounded Down displacement divided by the norm of all archived rounded Down outputs in the same units. Peak is the largest absolute displacement in real output units. At n=1024 the observed results were

| predictor | pooled ratio | median layer | peak |
| --- | ---: | ---: | ---: |
| U | 6.349% | 16.997% | 20.82 |
| U, UG | 5.053% | 10.128% | 22.16 |
| U, fixed UG/2 | 14.430% | 16.992% | 27.17 |
| U, fixed UG/2, UG² | 4.274% | 3.452% | 47.71 |
| also U²G | 4.181% | 3.384% | 47.70 |
| also four UG times input coordinates | 3.510% | 2.925% | 37.02 |
| all terms with a free UG coefficient | 3.085% | 2.698% | 35.74 |

On the simple square mask the sum of held squared errors weighted by Down column energies was 21.22% of the corresponding bilinear fit's cost on those same channels. This diagonal comparison omits joint terms. With only 256 replacements the simple square pooled ratio was 1.262% and the free fit gave 1.000%. [Per-layer rows](../../bench/akita-opening-chain/results/cubic-read/layers.csv) include concentration, joint energy and channel-index digests. [Reproduction](../../bench/akita-opening-chain/research/cubic-read/README.md) describes calibration. The test is conditional on already known states with real fitted coefficients. It establishes neither integer feasibility, quality on new trajectories nor proof savings.

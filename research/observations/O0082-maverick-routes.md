---
id: O0082
from: [I0225, I0226, I0227, I0228, F1556, E01931, E01940, E01941]
keywords: [Maverick, expert union, routed MoE, integer inference, sparse model, H100, projection, WikiText]
---

# A held-out batch touched 2,871 of 3,072 layer-expert pairs

The first 24 [held-out requests](../../bench/akita-opening-chain/results/omega/unseen/targets.csv) cover 1,024 causal positions each and one next-token prediction. [The replay](../../bench/akita-opening-chain/research/maverick-routes/README.md) used the public [FlashProve integer model and Maverick policy](https://github.com/anthropics/FlashProve/tree/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/examples/maverick) and a single H100 80 GB HBM3. The [completed audit](../../bench/akita-opening-chain/results/maverick-routes/h100/checked.json) matched all five GGUF shard hashes, the policy and KL, all input digests, the canonical digest over all 434 converted tensor checksums, the range checks and all 24 predicted IDs. The IDs also agree with the archived native and Ω-only columns. Earlier disconnected or stopped attempts lack this audit.

Each layer-expert pair covers three matrices with a total of 125,829,120 integers. Use the actual quantized storage of the corresponding tensors. Assume every expert is separately accessible and that skipping it is justified. Charge the rest in full.

| Causal positions | Requests | Windows | Mean active pairs | Mean routed GB that could be skipped |
|---:|---:|---:|---:|---:|
| 1,024 | 1 | 24 | 1,832.54 | 90.47 |
| 1,024 | 2 | 23 | 2,169.09 | 66.06 |
| 1,024 | 4 | 21 | 2,471.81 | 44.09 |
| 1,024 | 8 | 17 | 2,697.88 | 27.68 |
| 1,024 | 16 | 9 | 2,826.89 | 18.29 |
| 1,024 | 24 | 1 | 2,871 | 15.09 |
| 64 | 24 | 1 | 2,278 | 58.09 |

[All consecutive windows](../../bench/akita-opening-chain/results/maverick-routes/support.csv) of the indicated size come from the same batch. Windows overlap. The 24-request, 1,024-position saving is 15,091,630,080 bytes, 6.75% of the 223,472,517,120 routed source bytes. [Layer 45](../../bench/akita-opening-chain/results/maverick-routes/layers.csv) alone accounts for 114 missing pairs and 8,666,480,640 bytes. A single expert served 24,503 of 24,576 positions there. The other 23 expert layers used 97.04% of their pairs. At one request the mean saving reaches 40.48% of routed bytes.

The [separate six-limb projection diagnostic](../../bench/akita-opening-chain/results/maverick-routes/h100/reads.csv) read all 386,547,056,640 routed integers in 96 device intervals totaling 2,849.36 ms. Each expert and output piece had a direct integer check at one column. Weights were already on the device. These intervals leave out quantization, field reconstruction, the local input projections and the PCS. The 933.94 s worker elapsed includes network traffic, conversion, audit work and inference. The main process peak RSS of 41.54 GB excludes pages held only by receivers. PyTorch peak allocated and reserved memory were 52.07 and 61.52 GB. These boundaries do not measure a complete prover.

For the fixed 24-request control, [one shared model point](../intents/I0230-single-root.md) has a stronger case than a separate commitment per expert. A sparse opening still has a possible role for short prefixes, small batches or individual layers. The public [choice tensor](../../bench/akita-opening-chain/results/maverick-routes/h100/routes.npy) can test those hypotheses without downloading weights again. No inactive matrix may be dropped from an opening simply because a local input is zero.

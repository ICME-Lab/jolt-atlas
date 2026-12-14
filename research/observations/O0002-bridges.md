---
id: O0002
from: [I0143]
keywords: [Qwen3-0.6B, Q10, public intermediates, proof communication, lossless compression, Zstandard]
---

# Even losslessly compressed public intermediates exceeded 1,000 times the proof size

For Qwen3-0.6B Q10 on the first WikiText-2 validation window with P=1,024 and R=1, one request with shared registration had a 197,389-byte proof and 357,039,208 bytes of public intermediates. O and down together accounted for 117,514,892 bytes.

We tried 4 lossless encodings with Blosc 1.11.4, Zstandard 1.5.6 level 1 and 8 MiB frames. Shifting signs and reordering bits gave the smallest result at 285,202,924 bytes. Independent verification passed after decompression. Compression leaves the verifier's recomputation unchanged. This result gives no lower bound on encoding size.

See [sizes and check values by method](../../bench/akita-opening-chain/results/attention/traffic.csv), [per-layer breakdown](../../bench/akita-opening-chain/results/attention/public.csv) and [measurement conditions](../intents/I0143-traffic.md).

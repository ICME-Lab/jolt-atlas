---
id: O0007
from: [I0146, I0147, O0005]
keywords: [Qwen3-0.6B, residual stream, adjacent states, high limb difference, signed 16-bit decomposition]
---

# The high-part difference between consecutive states reached 127

For 9 Qwen3-0.6B Q10 inputs, we split each position and channel into a signed 16-bit low part and a high part scaled by 65536. We compared 426,524,672 adjacent pairs of values from the initial embedding through two updates per layer over 28 layers.

The largest absolute high-part difference was 127. The inputs p54, p216, p1024 and pmax each reached 127 at update 6. Only these 4 of 504 updates had a maximum of 127. Other inputs may exceed this boundary. Checking it at runtime and guaranteeing it for arbitrary inputs are distinct claims.

See [maxHdiff and over127 in the measurements](../../bench/akita-opening-chain/results/normal/residual.csv) and [the formulas used](../../bench/akita-opening-chain/research/normal/scan.py).

---
id: O0005
from: [I0146]
keywords: [Qwen3-0.6B, residual stream, normalization, signed 23-bit range, high limb, sparse correction, RMSNorm]
---

# Large residual states precluded uniform 23-bit encoding, but only a small fraction of coordinates needed high corrections

For Qwen3-0.6B Q10 we examined 9 inputs at 54, 216 and 1,024 positions. Each input covered 57 states from the initial embedding through both updates in each of 28 layers, along with their normalized values. Take the signed low 16 bits l and decompose each value as l+65536h.

The largest absolute state value was 8,348,279, exceeding the signed 23-bit range. The maximum |h| was 127 for states and 9 after normalization. On wiki00, h was nonzero in 314,288 of the 2×57×1,024×1,024 coordinates across states and normalized values.

The individual ranges alone are insufficient to bound the high-part differences needed for adjacent states. They also give no license to trust or omit corrections.

See [all 513 records](../../bench/akita-opening-chain/results/normal/residual.csv) and [the measured integer expressions](../../bench/akita-opening-chain/research/normal/scan.py).

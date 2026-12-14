---
id: O0031
from: [I0157, I0161, I0166, F0807, O0021, O0030]
keywords: [upper words, outlier features, channel occupancy, quantization, residual difference, Qwen3-0.6B]
---

# Occupied channels across time in two streams of high corrections

[The selected-key proof](../intents/I0166-selected-keys.md) sends two lists per residual stage and 120 per attention layer. [A pass over the eight verified packets](../../bench/akita-opening-chain/research/causal/slots.py) groups the entries by plane and channel, including padded rows. Each residual step contributes 1,024 possible channels per plane. Each attention head plane contributes 128. The [result](../../bench/akita-opening-chain/results/channel-slots/occupancy.csv) agrees with the active channel counts from the [independent transport parser](../../bench/akita-opening-chain/results/selected-keys/planes.csv). Four inputs were reproduced from the public archive.

For p1001, 1,040,486 nonzero high words occupied 12,758 channels across 715 planes. Their lists and lengths took 4,175,840 bytes. Adjacent residual inputs shared a nonzero channel 3,565 times when counted by channel and transition. Testing these differences independently alongside each occupied channel would require 16,323 time vectors. The largest absolute change across individual positions was 127. The [lossless transport](../../bench/akita-opening-chain/results/selected-keys/transport.csv) already reduces the combined state and attention side files to 1,241,382 bytes including their other contents.

The number of occupied channels ranges from 5,622 to 17,617. After adding overlapping transitions the range is 7,108 to 22,762. A fixed capacity of 16,384 channels does not cover wiki00 or wiki23 even before adding transitions. These are observations under one integer inference procedure on eight cases. The cases include overlapping prompts and two encodings of one trace. They provide no distributional guarantee for other inputs or models.

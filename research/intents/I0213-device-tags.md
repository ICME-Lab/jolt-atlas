---
id: I0213
from: [I0001, I0202, I0203, I0207, I0210, I0211, I0212, F1417, F1453, F1455, F1456, F1457, O0062, O0065]
keywords: [CUDA, transcript latency, pooled rejection, Akita, conditional pricing, barycentric coordinates, counter bitness]
---

# Can the short structured draws save serial work on Hopper?

Use the cyclic warp permutation and production codec from [the earlier experiment](I0203-cuda-duplex.md). The long draw supplies 9,510 extension elements through one serial state. A short draw uses seven four-way axes followed by a parallel expansion in the same field. Include the cost of that expansion and one subsequent public message and challenge. Keep every reader input synthetic. Compare the exact encoded outputs with the ordinary channel on the host. For the two large comparisons use the real vector sizes, keeping a separate pole draw for the late comparison.

Report mean trial counts separately from the sample of first successes. Use the actual per-site conditional prices at 120, 124 and 128. Include the original 255, 510 and 1,020 count draws and the short 39-element form. Compare both the 16-bit row masks of the original draws and the single shared mask of the tensor form. These measurements exclude the later sumchecks and the six-group opening. They cannot resolve the security of the whole transcript.

## Device result

[O0066](../observations/O0066-device-tags.md) compares the five short draws with both independent-weight controls and reports the search costs separately.

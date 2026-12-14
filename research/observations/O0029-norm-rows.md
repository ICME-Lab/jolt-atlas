---
id: O0029
from: [I0165, F0847, F0848, F0852, F0853, F0854, F0856, O0020, O0021, O0027, O0028]
keywords: [Qwen3-0.6B, RMSNorm, reciprocal rounding, virtual range proof, Akita, communication, verification cost, normalization labels]
---

# Moving all Q/K normalization labels into the state opening

On [eight Qwen3-0.6B Q10 requests](../../bench/akita-opening-chain/results/norm-rows/compare.csv) the [row proof](../intents/I0165-norm-rows.md) reproduced the inputs, predictions, digit commitment and attention commitment. It retained the quotient histogram, indices and high corrections byte for byte. The [standalone verifier](../../bench/akita-opening-chain/results/norm-rows/portable.csv) read four Akita commitment groups and no model matrices.

At height 1,024 all 688,128 labels disappeared. [Each packet](../../bench/akita-opening-chain/results/norm-rows/sizes.csv) lost 2,064,384 bytes of labels and 6,406 to 6,872 more bytes net because two larger trees replace four and the openings also change size. The state group has eight additional planes totaling 16,777,216 signed word bytes and the range products have 10,485,760 additional leaves. The short examples save fewer bytes since their earlier proof used only one interval tree.

For the 24-token prompt and 1,001 predictions the packet went from 10,727,962 to 8,657,172 bytes. Add 4,108 request bytes and 441,840 reusable bytes for 9,103,120 bytes in a self-contained example. [Reversible channel transport](../../bench/akita-opening-chain/results/norm-rows/transport.csv) used 2,944,559 bytes for the packet with majority grouping and shuffled compression, down from [4,654,675](O0021-channel-defaults.md). This is a transport size after decoding was checked. The raw transmitted witness still includes 917,504 bytes of winning key positions.

On the M3 Pro with four Rayon workers and the Metal trace, the first p1001 run took 61.48 seconds at 5,761,139,520 peak bytes. Its [grouped control](../../bench/akita-opening-chain/results/product-leaves/compare.csv) took 60.87 seconds at 5,671,797,312. The separate verifier went from 0.49 to 0.47 seconds. Process snapshots include startup and file I/O. One pair cannot separate small effects from noise.

For a full p54 join the first implementation failed at the final state equation. Leaves 120 through 127 and 128 through 143 use distinct range challenges. Keeping both vectors fixed this error. The [fresh reductions](../../bench/akita-opening-chain/results/norm-rows/relations.log) also rejected two histogram-preserving permutations and an incorrect projected value. The [packet checks](../../bench/akita-opening-chain/results/norm-rows/rejections.csv) rejected 113 changes. These tests cover concrete failure modes and do not establish a security level or zero knowledge.

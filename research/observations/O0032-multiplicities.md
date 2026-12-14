---
id: O0032
from: [I0167, F0878, F0884, F0887, F0890, F0893, F0900, F0902, O0030]
keywords: [binary lookup multiplicities, support bitmap, count forest, Akita, full inference, lossless transport, Qwen3-0.6B]
---

# Replacing six histograms leaves the lookup reductions on the wire

[The eight Q10 requests](../../bench/akita-opening-chain/results/multiplicities/compare.csv) all passed independent verification with the [committed count format](../intents/I0167-multiplicities.md). [The size and projection checks](../../bench/akita-opening-chain/results/multiplicities/sizes.csv) compare all 65,536 bitmap entries with the original quotient multiplicities. They also compare the original high corrections, input, answer, model, digit proof commitment and attention commitment. The difference in [four repeat runs](../../bench/akita-opening-chain/results/multiplicities/checked/compare.csv) is that each retained model projection was checked against a direct read. All 16 public files per case agreed exactly.

At height 1,024 the six tables remove 1,572,864 bytes. They cost 8,192 bytes of support, 43,008 bytes of product reductions and 192 terminal bytes before the variable-length openings. The twelve additional state planes occupy 25,165,824 bytes of signed 16-bit storage. On p1001 the actual saving from [the selected-key control](O0030-selected-keys.md) was 1,521,165 bytes. The packet totals 6,223,190 bytes or 6,669,137 including the 4,108-byte request and 441,839 reusable bytes. The QA and state reduction messages alone take 1,068,496 and 148,512 bytes. The six forest reductions accounted for 93,796,918 ns to prove and 898,794 ns to verify, excluding the additional state work. Whole-process times were 62.81 and 0.46 seconds, respectively, with a prover peak of 5,688,050,176 bytes on the M3 Pro with four workers. This single run is a local reference.

[The lossless transport](../../bench/akita-opening-chain/results/multiplicities/transport.csv) fell from 2,769,105 to 2,276,295 bytes on p1001. The saving after compression ranges from 109,458 to 494,817 bytes across the eight requests. The uncompressed saving is larger because many counts are small. All restored bytes were checked before assigning this size.

[The public examples](../../bench/akita-opening-chain/results/multiplicities/replay.log) were also verified using a separately built executable without model matrices or Metal. [The verifier rejected 160 packet changes](../../bench/akita-opening-chain/results/multiplicities/rejections.csv). [Fresh reductions](../../bench/akita-opening-chain/results/multiplicities/relations.log) failed for a wrong count at zero, an equal-value nonbinary carry, swapped bitmap entries and permuted counts. These tests do not certify soundness of the whole protocol. Support, weighted sums, energies and individual high corrections are still public.

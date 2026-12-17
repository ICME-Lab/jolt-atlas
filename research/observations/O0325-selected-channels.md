---
id: O0325
from: [I0613, I0614, I0616, I0617, F3898, F4159, F4170, F4192, F4193, F4194, F4195, F4196, F4197, F4198, F4199, F4200, F4201, O0312, O0319, O0320, O0322, O0323, E04398, E04404, E04405, E04407, E04412, E04413]
keywords: [Qwen3-0.6B, H100, proof bytes, range test, selected channels, signed word, QKV, sparse corrections, end to end, verifier time]
---

# One channel list replaces 570,670 public high digits

The [selected channel rule](../intents/I0617-selected-channels.md) is tested on the previous 24-token prompt, 1,024 positions and 1,001 supplied predictions. All exact predictions, energy reports and the original final packet digests match the three common [run 72 controls](O0320-final-read.md). The inference and sampling rules are unchanged. These are experimental protocol domains with the [same optimized reader](O0322-rational-runs.md).

## Compare on one device

| Arm | Range planes | Trace planes | Bytes | H100 ms | Predictions/s | Reader ms | Reserved MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prior final | 943 | 456 | 9,414,522 | 646.94 | 1,547 | 231.63 | 29,482 |
| Signed C | 944 | 456 | 9,414,262 | 646.53 | 1,548 | 231.01 | 29,482 |
| Four | 948 | 460 | 6,593,454 | 646.47 | 1,548 | 219.30 | 29,554 |
| Eight | 952 | 464 | 6,575,321 | 647.95 | 1,545 | 217.05 | 29,626 |

[Summary](../../bench/akita-opening-chain/results/qwen3-row-cost/run73/summary.csv) and [raw replays](../../bench/akita-opening-chain/results/qwen3-row-cost/run73/replays.csv) on a secure H100 80 GB HBM3 with CUDA 13.2. One independent-vector lane. Seven retained warm samples after two warmups in each order. Include token upload, CUDA graph, full returned packet and wait. The response is supplied. The host does no proof calculation in the replay. No online decoding, external compression or verification enters the device times. The [reader samples](../../bench/akita-opening-chain/results/qwen3-row-cost/run73/reader-replays.csv) use three workers on an M3 Pro after registration, four warm samples per order. CPU times are local observations. The observed GPU range for four is 645.52–647.33 ms, for eight 646.47–648.81 ms. The small time differences are not a stable speed ranking.

The chosen arms share padded widths of 960 and 512 at this length. The [37 preparations](../../bench/akita-opening-chain/results/qwen3-row-cost/run73/setup.csv) read 1,545,601,024 weight bytes each from the mounted 50 GB volume at 0.716–1.679 GB/s, median 1.546 including repeat hits. Median load and graph capture were 4.206 s and 0.101 s. Reservations include the persistent and replay allocations reported by the program. They are distinct from measured live bytes. Compared with final, eight adds 144 MiB of reservation. Its [median return](../../bench/akita-opening-chain/results/qwen3-row-cost/run73/phases.csv) took 0.140 ms after a 0.020 ms upload. Median device time before the range stage rose from 127.55 to 128.85 ms. Reader row parsing went from 12.47 to 7.93 ms and range products from 47.74 to 41.41 ms.

## Which bound, which bytes?

The final control relies on a signed C premise for F4170. The box arm adds a live positive membership for C+32,768, including the positions before the suffix. Claims about the changed protocol use this check. The 260-byte difference at fixed prefix and application is in the native suffix. Lifting a selected Y uses both word tests before the registered numerator bound. The [integer and projection lemmas](../Akita/SelectedChannels.lean) separate a physical low membership from a logical Y read. The new high words must be in range even if a slot is unused. The measured small digits of honest examples never supply this bound.

At each projection the device selects complete frequency bands for the global budget and emits the local channel numbers in ascending order. With 4,096 slots, the threshold is four occurrences, selecting 3,960 columns and leaving 4,871 edits. With 8,192 slots all 7,089 occupied columns fit. The [list](../../bench/akita-opening-chain/results/qwen3-row-cost/run73/columns.csv) then uses 14,626 bytes. The [public prefix](../../bench/akita-opening-chain/results/qwen3-row-cost/run73/verified.csv) falls from 8,801,299 to 5,962,127 bytes. The application rises by 256 bytes and the native suffix changes from 224,291 to 224,266 bytes relative to box. Four more planes after the first four cost 72 MiB and save 18,133 bytes in this packet. The 1,024-target top-twenty shape leaves 7,492 edits with four planes and none with eight. This is an evaluation check with a mismatching response.

The paired four and eight packets are 7,206,712 and 7,188,906 bytes with medians 1,170.51 and 1,171.34 ms and reader medians 435.54 and 440.75 ms. An [offline separated transport](../../bench/akita-opening-chain/results/qwen3-row-cost/run73/transport.csv) reconstructs each authenticated packet. On the one-lane history its eight-plane result is 3,273,123 bytes, including 1,369,031 for head codes. This lossless coding preserves the visible labels. It is outside the GPU run.

## Independent checks and limits

All 158 ordinary replays produced the expected digests and reports. The [101 decisions](../../bench/akita-opening-chain/results/qwen3-row-cost/run73/checked.csv) comprise 28 accepted packets and 73 rejected controls. The direct one-position schedule, ragged inputs, 151 predictions under ordered sampling and both single-lane formats are represented. Five separately regenerated inconsistent proofs changed the coarse column, a packed high word, a physical low, the range copy of C or an unused high slot. All failed verification. Ten malformed map checks cover local counts, local bounds, duplicate columns, total capacity and simultaneous selection and sparse correction. Strict reproduction rejects mismatches even when the evaluation succeeds. The GPU separately [rejected 19 invalid requests](../../bench/akita-opening-chain/results/qwen3-row-cost/run73/bad-requests.csv). All [reported energy pairs](../../bench/akita-opening-chain/results/qwen3-row-cost/run73/energies.csv) and selected lists were checked against the baseline.

All [28 application schedules](../../bench/akita-opening-chain/results/qwen3-row-cost/run73/challenges.csv) agree with instrumented reads. Per long vector there are 5,927 draws, 16,047 elements and 7,197 counted application calls. Over [56 depth pairs per interface](../../bench/akita-opening-chain/results/qwen3-row-cost/run73/prices.csv) the conditional peak stays 10 in independent-vector mode and at most 26 on the original lane. The [work model](O0312-work-factor.md) still depends on the extraction, binding, hash and integer arguments. This test adds no end-to-end security-bit claim. See the [reproduction procedure](../../bench/akita-opening-chain/research/qwen3-row-cost/README.md).

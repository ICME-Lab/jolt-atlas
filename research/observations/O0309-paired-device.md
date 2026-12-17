---
id: O0309
from: [I0599, I0603, I0604, F4034, F4035, F4036, F4039, F4042, F4043, O0303, O0304, O0307, O0308, E04263, E04264, E04265, E04270, E04272, E04274]
keywords: [Qwen3-0.6B, H100, GPU, domain separation, two transcripts, conditioned errors, strict reader, 1001 predictions]
---

# Independent projections and two complete opening sets on one H100

## Matched run

A [single H100 80 GB HBM3](../../bench/akita-opening-chain/results/qwen3-soundness/paired/machine.json) ran the same CUDA 13.2 author executable and public registration for all three protocols. The [example](O0297-strict-response.md) is the same fixed 24-token prompt and 1,001 supplied targets, 1,024 input positions and greedy policy as [the earlier throughput measurement](O0303-trace-forms.md). Measure prepared proof generation, including the 4,128-byte request copy, integer inference, commitments, all Fiat–Shamir calls, native openings, packet assembly, return to mapped memory and one final host wait. This excludes setup, file I/O and independent CPU verification. There is no autoregressive generation in this measurement.

Use split counters and overlapping plan executions. The order was original, vectors, pair, additional controls, pair, vectors, original. Each measured block ran eight copies of the same request. Omit the first two in each block. The [summary](../../bench/akita-opening-chain/results/qwen3-soundness/paired/summary.csv) pools the other twelve by profile. The [raw replays](../../bench/akita-opening-chain/results/qwen3-soundness/paired/replay.csv) include warmup and other histories.

| Required reader | Median ms | Min to max ms | Predictions/s | Packet bytes |
|---|---:|---:|---:|---:|
| check | 654.7425 | 653.7373 to 657.0014 | 1,528.85 | 19,481,979 |
| check-vectors | 654.3827 | 653.5966 to 655.1181 | 1,529.69 | 19,481,675 |
| check-pair | 1,182.0490 | 1,179.7090 to 1,186.1886 | 846.83 | 20,095,966 |

Each reserved 30,819,745,792 bytes (28.703125 GiB) on replay. This is a device allocation delta. [Load and capture times](../../bench/akita-opening-chain/results/qwen3-soundness/paired/setup.csv) are separate. The single-lane difference is within run variation. Repetition adds about 81% elapsed time and 3.15% bytes over standalone vectors. The common lead took 127.44 ms, the two suffixes 526.84 and 527.76 ms. Of the second suffix, about 164.64 ms went to ranges, 186.62 ms to lookup and 109.12 ms to the three openings. Medians of individual intervals need not sum to the median of the total.

## What changed

The [versioned projection rules](../../qwen3-proof/device/lookup.cuh) use independent entries for three vectors. The [transcript](../../qwen3-proof/device/transcript.cuh) separates the starts, leaves, parent, main calls and bulk addresses. The first 8-byte magic of either parsed vector lead is Q3cuda02. The ordered starts use Q3cuda02 then Q3twin02. Bulk indices start at one. All three native sessions receive distinct pairs of extension elements from the lane's last draw. The [graph](../../qwen3-proof/device/main.cu) reuses its suffix buffers after committing all first-lane bytes to the device packet. Only the final return accesses the mapped output. No host step reads a challenge, intermediate length, proof element or status between lanes.

The [packet breakdown](../../bench/akita-opening-chain/results/qwen3-soundness/paired/packets.csv) is 16 bytes of framing, 18,867,495 bytes of common lead and suffixes of 614,180 and 614,275 bytes. The primary proof equals the independent single-vector packet byte for byte. The [reader](../../qwen3-proof/src/protocol.rs) independently authenticates both suffixes and all [six opening frames](../../bench/akita-opening-chain/results/qwen3-soundness/paired/native-frames.csv) and checks the computed lead offset twice. The reference digest of the original packet also matches run 66.

## Controls

Across [87 submissions](../../bench/akita-opening-chain/results/qwen3-soundness/paired/cases.json), 80 produced packets and seven invalid device inputs produced [status 1 and no bytes](../../bench/akita-opening-chain/results/qwen3-soundness/paired/rejected.csv). Repetitions were byte-identical. The [18 distinct outputs](../../bench/akita-opening-chain/results/qwen3-soundness/paired/verified.csv) comprise three formats for the public history and 15 further pairs. All decisions and boundary reports agree with run 66. The paired greedy histories include both a discrepancy at zero-based index 39 and one at the very last target. The public top-20 history matches all 151 decisions. The 16 paired cases cover all seven time heights.

The [60 independent reader calls](../../bench/akita-opening-chain/results/qwen3-soundness/paired/checks.csv) include 41 expected rejections. Checks cover strict mismatches, format confusion, length changes around the actual seal, swapped or duplicated suffixes, a changed request and registration pin, damaged common data, both field streams, all six openings, truncation and trailing data. The short test for detaching the primary succeeds under its prescribed standalone domain. Detaching the second fails under that same domain.

The [first run](../../bench/akita-opening-chain/results/qwen3-soundness/paired/initial/replay.csv) failed overall because the 513-position control specified greedy for a sampled input. Its two submissions correctly failed at the input guard. After checking every valid shape against its encoded header, only the method width in that plan changed. All 17 earlier [output hashes](../../bench/akita-opening-chain/results/qwen3-soundness/paired/initial/digests.json) recurred. The initial medians were 654.50, 654.43 and 1,180.40 ms. They are excluded from the primary comparison.

These controls measure the price of a conjunction. They do not prove the [two-hit hypotheses](O0307-query-budgets.md). A common reduction error is still paid once. Even small separate fibers can coincide exactly as in [F4043](../Akita/OnlineRetries.lean). Retain the original default and require a trusted explicit choice for each alternative.

---
id: O0379
from: [I0001, I0723, I0724, I0725, I0726, O0376, O0378, E05217, E05218, E05219]
keywords: [Qwen3-4B-Instruct-2507, Akita, complete GPU transaction, six openings, H100, exact candidates, rotary products, repeated proof]
---

# First complete 4B comparison

Use [the registered integer function](O0378-q40-device.md) and its two 24-token prompts with 1,001 generated tokens each. A third stop case has a 21-token prompt and 12 response tokens. The [author](../../qwen3-4b-proof/device/main.cu) for run 90 at revision `73e85080e` receives 4,128 bytes of public input including the lengths, policy, limit and tape slots. It includes all 36 layers, both generalizations of the one-product test, the overlaid attention product and the complete tied vocabulary. Run one application lane. The late histogram, early trace and four fixed weight commitments use six Akita openings. The CPU transfers requests, dispatches the fixed sequence, synchronizes once and reads returned bytes. It has no access to intermediate challenges or proof messages during the timed transaction.

The [long log](../../bench/akita-opening-chain/results/qwen3-4b/run90/baseline.log) records a history warmup, then space, then history on one H100 80 GB HBM3. Use the wall interval around the pinned input upload and mapped return. CUDA event intervals include waiting on the other five opening streams. Loading the weights into GPU memory over the volume took 1,564.878 ms here. From startup through setup took 4,049.950 ms and graph preparation took another 66.306 ms. The device memory delta reached 69,153,587,200 bytes, including a reserved arena of 41,875,931,136 bytes with a high water mark of 39,116,894,208. This is allocation including unused reserve, with no measurement of total physical residency.

| Request | Prepared ms | Decisions per second | Bytes | Independent check ms |
|---|---:|---:|---:|---:|
| Space | 1593.525 | 628.17 | 2,864,668 | 446.731 |
| History | 1594.851 | 627.65 | 2,866,286 | 452.476 |
| Short stop, cold replay | 1580.481 | 7.59 | 2,821,353 | 441.379 |

The [short run](../../bench/akita-opening-chain/results/qwen3-4b/run90/short.log) still uses 1,024 dense time slots. The [reader](../../bench/akita-opening-chain/results/qwen3-4b/run90/reader.log) starts from the registered 912,428 bytes. It checked the statement, all supplied targets and the stopping rule. Each case was checked once. It reported 33.386 ms of initial setup. The two history packets match bit for bit with another request in between. The [digests](../../bench/akita-opening-chain/results/qwen3-4b/run90/packets.sha256) identify the outputs.

The 667.333 ms target leaves approximately 445 ms after the 222 ms forward calculation. For space alone, the occurrence and column tests took 421.43 ms, openings 284.17 ms and word ranges 245.86 ms. Even removing one of these phases entirely would be insufficient. This initial measurement covers greedy responses on a small group of inputs. It gives no inference quality guarantee outside that workload and no end-to-end security level.

---
id: O0289
from: [I0238, I0587, O0288, E04173, E04174, E04176, E04179]
keywords: [RunPod, network volume, Qwen3-0.6B, cache migration, SHA-256, H100, proof reproducibility, read bandwidth]
---

# A 50 GB replacement reproduced all twelve Qwen objects and four complete proofs

[Inventory](../../bench/akita-opening-chain/research/volume/survey.py) on the 300 GB US-CA-2 source found only the Maverick tree and the Qwen tree. Retain the latter. Its twelve files used 3,436,771,091 bytes. The [manifest](../../bench/akita-opening-chain/results/volume/migration.json) records the old and new reads including SHA-256. The 50 GB worker accepted the same size and digest for every file. These checks establish continuity with a prior deployment. Trust in the registered model remains separate.

[Import](../../bench/akita-opening-chain/research/volume/migration.py) copied constants, bounds, the CUDA archive and its build receipt through the controller. It reused five independently matching stack setups, fetched the pinned public BF16 object, repeated the integer conversion and restored the Q10 embedding. This avoided transferring multi-gigabyte objects through the controller. No Maverick data were copied. Moving back to Maverick will require reacquisition and additional storage.

| Reading 1,545,601,024 bytes of converted weights | 300 GB | 50 GB |
|---|---:|---:|
| [Source](../../bench/akita-opening-chain/results/qwen3-device/run46/setup.csv) and [destination](../../bench/akita-opening-chain/results/qwen3-device/run48/setup.csv) large case, seconds | 0.952224 | 0.808002 |
| Effective decimal GB/s | 1.623 | 1.913 |
| Separate sequential read with SHA-256, seconds | 1.168181 | 1.120506 |

The initial source read took 3.334968 seconds (0.463 GB/s). Both large-case reads followed earlier calls on the same worker. The replacement had already been written and checked. Cache state was uncontrolled. This does not establish a cold read rate or an advantage from reducing the allocation.

We compared [source](../../bench/akita-opening-chain/results/qwen3-device/run46/verified.csv) and [replacement](../../bench/akita-opening-chain/results/qwen3-device/run48/verified.csv) proofs as actual byte arrays and by SHA-256. All four matched and passed the independent reader. Its two positive controls and 28 rejections agreed. The large case is a statement about evaluation, including its reported mismatches. See [O0288](O0288-device-author.md) for policy details.

The worker guard removed the old stopped Pod after 1,201 seconds. Once all attachments were gone we deleted the old allocation. A fresh lookup confirmed the US-CA-2 replacement and absence of the source. [Source accounting](../../bench/akita-opening-chain/results/volume/storage.json) ends its reserve at retirement. [Replacement accounting](../../bench/akita-opening-chain/results/volume/storage-50.json) includes the overlap. The conservative total at the changeover was USD 32.65148583, including USD 3.197 reserved for storage.

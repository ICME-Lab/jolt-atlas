---
id: O0088
from: [I0238, O0086, E02002, E02004, E02011]
keywords: [RunPod, network volume, shared mapping, throughput, GGUF, SHA-256, model loading]
---

# Reading all five Maverick files on a replacement Pod

A 300 GB high-performance Network Volume in US-CA-2 held the original 232,134,674,688 bytes in [1,155 contiguous ranges](../../bench/akita-opening-chain/results/volume/ranges.txt). Reassembling each of the five ordered streams gave the [same five SHA-256 digests](../../bench/akita-opening-chain/results/maverick-products/h100/source-audit.json) as the public source. One H100 worker populated it. A later H100 worker loaded all model bytes exclusively from the existing volume. The Pod lifecycle and the storage lifetime are independent.

| Measurement | Wall seconds | Decimal GB/s |
|---|---:|---:|
| [Initial 50-worker download, hashing and durable range writes](../../bench/akita-opening-chain/results/volume/fill.json) | 527.216 | 0.440 |
| [New Pod, first read submission through last byte](../../bench/akita-opening-chain/results/maverick-products/h100/volume.json) | 43.687 | 5.314 |
| Same start through last ordered source hash | 43.893 | 5.289 |

The [reader](../../bench/akita-opening-chain/research/maverick-products/receive.py) spent a further 0.423 s before submission checking metadata and allocating mappings. Twelve threads filled anonymous shared storage in calls of up to 4 MiB. Five hashers consumed completed ranges in order while the GPU calibrated tensors. The elapsed times overlap. The full preparation returned after 479.799 s. The slow step after mounting was independent integer calibration. The acquisition path includes work absent from the reader. This is application delivery speed on a newly provisioned client with uncontrolled server caching and possible shared physical hosts.

[Short disjoint reads](../../bench/akita-opening-chain/results/volume/fresh.log) while the earlier slow reader ran gave 0.092–0.098 GB/s into fresh NumPy buffers and 2.645–4.558 GB/s into shared mappings for 12 ranges of 192 MiB. A prefilled destination reached 4.381 GB/s. The [repeated pilot](../../bench/akita-opening-chain/results/volume/pilot.log) reached 43.43 GB/s on the same few ranges. Neither is representative of reading the full source. The experiment does not isolate a kernel or filesystem cause.

The [persistent layout](../../bench/akita-opening-chain/research/volume/README.md) includes 1,005,908 bytes of calibration and layout data, the interval index and two [fixed registration inputs](../../bench/akita-opening-chain/results/maverick-products/h100/registration.json) totaling 1,123,549,184 bytes. It needs about 233.26 decimal GB before filesystem overhead. Keep the catalog, model identity and accepted receipt outside the volume as independent references. Retain the volume across workers while the study uses it. Include storage during idle hours in the [same cumulative allowance](../../bench/akita-opening-chain/results/volume/attempts.json). The [posted bucket](../../bench/akita-opening-chain/results/volume/storage.json) identifies the high-performance tier, USD 0.05833 per hour for this volume, consistent with [USD 0.14 per GB per month](https://www.runpod.io/pricing). The earlier estimate in the first attempt records assumed standard storage. The [updated guard](../../bench/akita-opening-chain/research/volume/budget.py) uses at least USD 0.065 per touched UTC hour, checking the individual posted charges.

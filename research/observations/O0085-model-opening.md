---
id: O0085
from: [I0233, O0084, F1577, F1578, F1579, F1580, F1581, F1582, E01960, E01961, E01962, E01963]
keywords: [Akita, full model opening, independent verification, Maverick, H100, W13, registration, common point, synthetic weights]
---

# A single authenticated opening covered all 373 synthetic weight polynomials

The [driver](../../bench/akita-opening-chain/research/model-opening/README.md) registered every one of the 400,505,700,352 physical entries of the synthetic [W13 diagnostic](O0084-dense-rounds.md), including its zeros. It used one H100 80 GB HBM3 and 22 CPU threads. The ordinary Akita prover and verifier used the pinned catalog, the public setup check and one commitment of 256 bytes. Registration included [eight independent coefficient checks](../../bench/akita-opening-chain/results/model-opening/h100/driver.log) with both matrix rows, signs and padded blocks. The checks lasted 0.126 s within a total of 15.895 s after setup. The device transforms took 9.046 s. The [inner operation](../../bench/akita-opening-chain/results/model-opening/h100/registration.json) transferred 536,870,912 setup bytes and 586,678,272 inverse-residue bytes, yielding 195,559,424 bytes of canonical inner images.

| Phase | [Trial zero](../../bench/akita-opening-chain/results/model-opening/h100/timings0.json) | [Trial one](../../bench/akita-opening-chain/results/model-opening/h100/timings1.json) |
|---|---:|---:|
| Client preparation, first scan, reduction and partial readback (s) | 1.710 | 1.598 |
| Opening including second scan and response (s) | 10.035 | 10.114 |
| Total online interval (s) | 11.746 | 11.712 |
| Sparse response within the opening (s) | 3.723 | 3.595 |
| Akita proof (bytes) | 78,756 | 78,684 |
| Per-slot packet (bytes) | 101,156 | 101,084 |
| Verification after setup in a fresh process (s) | 0.059 | 0.117 |

Two distinct trial seeds used the same fixed registration. Each proof consumed 24,444,928 bytes of partials and one fresh 134,217,728-byte response. Verification passed in a separate Linux process and again [on arm64](../../bench/akita-opening-chain/results/model-opening/replay.log). Each [individual packet](../../bench/akita-opening-chain/results/model-opening/clients.csv) reconstructed the corresponding public statement without peer messages. The 48 views rejected six local alterations apiece. A separate invocation verified the retained slot-23 packet alone and rejected six changes at the PCS boundary. Expected slot, claim and registration anchor are external. These tests do not establish adversarial or noninteractive security.

The producer process peaked at 8.633 GB RSS. The highest 50 ms cgroup sample was 9.373 GB. PyTorch reached 44.413 GB allocated. The [native control](../../bench/akita-opening-chain/results/omega/unseen/metrics.json) averaged 172.48 s per batch with a 28.9-core quota and the real model. The 11.7 s intervals omit model loading and conversion, inference, embedding, construction and authentication of local input and output traces, application soundness work and verification. This is evidence for measuring those remaining costs at scale. There is no matched end-to-end comparison yet.

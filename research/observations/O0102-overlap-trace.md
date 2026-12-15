---
id: O0102
from: [I0255, O0100, E02088, E02096, E02097]
keywords: [Maverick, H100, Akita, proof latency, CPU overlap, pipeline, trace memory, signed response]
---

# Overlapping one Akita opening saved 54.05 seconds with byte-identical proofs

The [new schedule](../../bench/akita-opening-chain/research/overlap-trace/README.md) let the next layer run after sending the first signed response. The suspended producer held the prior 6.51 GB digit array through the next inference, encoding and image transforms. The single CPU prover finished its previous job before receiving the next commitment. At the tail the producer collected the final proof after the common reduction. The application and challenge sequence were unchanged.

The [comparison](../../bench/akita-opening-chain/results/overlap-trace/compare.log) used the same resumed H100 Pod, the same 13-thread CPU configuration, source and 24 fixed requests as [the serial replay](O0100-live-trace.md). It found identical bytes in all 48 complete trace records, occurrences, projection data and the registered model proof. The [fresh audit](../../bench/akita-opening-chain/results/overlap-trace/all/verify.log) recovered the same statements from every client and verified the two isolated slots with their negative controls. No signed response retry occurred. A [separate host test](../../bench/akita-opening-chain/results/overlap-trace/control.log) covered retries.

| Measurement | Serial | Overlapped |
|---|---:|---:|
| Layer loads, attention and feed-forward, s | 62.206 | 60.348 |
| Occurrence and early reductions, s | 54.719 | 56.532 |
| Exposed trace work, s | 97.527 | 43.227 |
| Replay through common reduction, s | 220.760 | 166.415 |
| Final model opening, s | 39.458 | 39.747 |
| Online through proof receipt, s | 260.325 | 206.274 |
| Worker including setup and local checks, s | 348.468 | 293.168 |
| Peak allocated, GB | 76.384 | 76.384 |
| Peak reserved, GB | 81.137 | 81.942 |
| Highest sampled cgroup counter, GB | 245.170 | 245.177 |

Of 19.126 s exposed during trace openings, 4.761 s ran through sending the first signed response and 14.365 s elapsed after resumption. Of this latter interval 14.360 s occurred before the 23 following dense layers. The longer routed computations left just 0.0023 s exposed over 24 cases. The 66.416 s overlap window can include idle time waiting for the application to read the pipe. It cannot directly measure CPU usage. The [volume](../../bench/akita-opening-chain/results/overlap-trace/all/h100/volume.json) delivered 5.919 GB/s. Preparation and registration took 43.159 s and 6.475 s respectively.

The 20.8% lower online time is a paired observation with uncontrolled host load and cache state. A second prover would have little remaining wait to remove after the longer layers. All public counts, trusted head values and limitations of O0100 remain.

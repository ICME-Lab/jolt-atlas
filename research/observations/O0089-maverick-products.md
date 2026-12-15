---
id: O0089
from: [I0234, I0235, I0237, I0239, O0082, O0085, O0086, O0088, E02012, E02013]
keywords: [Maverick, integer inference, projected product, Akita, registration, H100, common opening, trusted boundary]
---

# One real model opening matches 24 integer requests

The [worker](../../bench/akita-opening-chain/research/maverick-products/README.md) used a single H100 80 GB HBM3 with a 13.6 CPU quota and a 251 GB host limit. It replayed the first 24 held-out requests, each with 1,024 positions. It matched all 24 predictions and the digest of 589,824 expert selections against [O0082](O0082-maverick-routes.md). All five source hashes, the independently recomputed 434 integer tensor digests and 433 non-embedding product layouts matched. The model has 399,676,866,560 authenticated coefficient positions before padding, organized into 373 W13 polynomials.

| First run stage | Seconds | Scope |
|---|---:|---|
| [Source preparation](../../bench/akita-opening-chain/results/maverick-products/h100/source-audit.json) | 479.799 | Includes overlapping [volume read](O0088-volume.md), integer checksums and reordering |
| [Registration](../../bench/akita-opening-chain/results/maverick-products/h100/registration.json) | 29.918 | Key, transforms, direct checks, returned pin and persistence |
| [Integer replay and projection](../../bench/akita-opening-chain/results/maverick-products/h100/trace.json) | 56.636 | 62,290,263,552 unshifted scalar outputs, projected on device |
| [Opening](../../bench/akita-opening-chain/results/maverick-products/h100/opening.json) | 27.608 | Common reduction, authenticated model proof and one actual response |
| [Online span](../../bench/akita-opening-chain/results/maverick-products/h100/completed.json) | 84.331 | Starts before replay and ends at proof receipt, including the transition |

The layer breakdown was 13.355 s loading and decoding, 14.361 s for attention and 27.826 s for feed-forward work. [Transfer counters](../../bench/akita-opening-chain/results/maverick-products/h100/traffic.json) give 232,119,595,520 compressed bytes for inference and 231,537,697,280 bytes on each of the registration, first and response passes. These are host-to-device bytes after a single volume read. Transfer, decoding and kernel timers can overlap. The peak PyTorch allocations were 64.639 GB in replay and 66.992 GB during opening. The maximum reserved in replay was 71.247 GB. The 50 ms cgroup sampler saw 245.191 GB including file-backed and shared pages. These counters have different scopes from the earlier NVML and process RSS measurements.

The [local audit](../../bench/akita-opening-chain/results/maverick-products/h100-verify.log) checked the identity, all 24 packet reconstructions and 216 changes to slots, packet fields or trusted inputs. The independent Akita verifier accepted the [isolated slot 23](../../bench/akita-opening-chain/results/maverick-products/client) and rejected its six controls. The [worker verifier](../../bench/akita-opening-chain/results/maverick-products/h100/driver.log) took 0.055949 s for the shared statement after setup. The 101,200-byte packet contains 976 bytes of local claims and rounds, 15,456 bytes of other-slot hashes, 5,968 bytes of shared model values and 78,800 bytes of Akita proof. The claim and 52 input reads need an externally authenticated 848-byte boundary. The pin, statement context, catalog and verifier setup are separate.

Every projected output matched the model reduction. All 1,248 terminal inputs matched a direct contraction. The worker also checked one column per polynomial and 52 response coefficients independently. [Deferring the boundary](../../bench/akita-opening-chain/results/trace-inputs/defer-real.log) agreed on the original 480 quadratic steps. The [one-plane continuation](../../bench/akita-opening-chain/results/trace-inputs/plane-real.log) used real public weights and routing but synthetic input cells.

The model projection is known before replay in this diagnostic. Verification assumes a trustworthy registration and boundary. It does not prove the derivation of the trace, embedding, nonlinear steps, routing or final token. The [native run](../../bench/akita-opening-chain/results/omega/unseen/metrics.json) measured a mean 172.476 s interval over four post-startup releases with a different CPU quota, memory accounting, workload boundary and proof coverage. The difference is a guide to further experiments. It does not establish parity or a speedup for complete proofs.

---
id: O0418
from: [I0785, O0412, E05536]
keywords: [Q4Head38, Q4Twin38, SHAKE256, transcript replay, Fiat-Shamir, guard, pinned reader, bulk expansion]
---

# Outer draw order on accepted Q4 packets

The [independent replay](../../bench/akita-opening-chain/research/qwen3-4b/soundness/tape.py) reconstructs the binding input from request fields, the 1024-leaf seal, the two work predicates, all scalar and vector challenges including unused draws, and the offset at the start of the native frame. It uses Python SHA3-256 and SHAKE256 and does not read any of the logging copy's values to advance. It compares each call kind, offset, arity and digest of the updated chain and all canonical outputs to an instrumented temporary copy of the [reader](../../qwen3-4b-proof/src/wire.rs). The uninstrumented locked build passed strict checking in each case and gave identical report bytes.

| Packet | Live | Targets | Lead B | Native body B | File B |
| --- | ---: | ---: | ---: | ---: | ---: |
| history | 1024 | 1001 | 55265 | 80394 | 259407 |
| sum | 32 | 12 | 3855 | 80422 | 208025 |
| space | 1024 | 1001 | 56357 | 80414 | 260519 |
| sample | 21 | 1 | 4407 | 80453 | 208608 |
| history-pair | 1024 | 1001 | 55265 | 80394 + 80323 | 463494 |

Across six lane traversals each had 3767 matched draw boundaries. The lead step, 3764 later steps, 2139 bulk expansions and two accepted guard trials give 5906 distinct outer SHAKE addresses within each traversal. This excludes SHA3 calls, failed trials by an author, and native calls. The first history lane repeats exactly in the pair. Its twin uses a separate initial domain and shares the lead. After the lead and before the native length every continuation had 7716 fields, one 256-byte root and two 16-byte nonces, totaling 123744 bytes. The two session elements are among the 20868 extension outputs. The [data](../../bench/akita-opening-chain/results/qwen3-4b/soundness/tape.json) include reader file digests, per-stage totals and tape fingerprints.

## Reproduction and scope

Use the release prerequisites, Rust 1.99.1, and Python 3.12 with assertions enabled from the checkout. Set CARGO_TARGET_DIR to an absolute temporary build directory if desired.

```sh
base=bench/akita-opening-chain
python3 -B "$base/research/qwen3-4b/soundness/tape.py" > /tmp/q4-check-tape.json
cmp /tmp/q4-check-tape.json "$base/results/qwen3-4b/soundness/tape.json"
```

These examples exercise both policies, short and full histories, and paired framing. They establish a reproducible correspondence check on their exact bytes. They supply no distributional test, estimate of adversarial work, or guarantee for arbitrary accepted inputs. The native body was verified by the release reader and excluded from independent transcript reconstruction.

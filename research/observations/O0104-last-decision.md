---
id: O0104
from: [I0257, O0103, F1664, F1665, F1666, F1667, F1668, F1669, E02103, E02107, E02108, E02111, E02112, E02114]
keywords: [Maverick, first maximum, projected head, H100, unrounded score, vocabulary, binary gap, signed activation, Akita]
---

# Authenticating the selected token for a bounded head input

The [last-trace worker](../../bench/akita-opening-chain/research/last-decision/README.md) checked the 202,048-way first maximum for each of the same 24 requests. Each recipient supplies the expected token. The prover supplies its signed score. The proof checks both the projected logits and the 5,120-entry input projection that were trusted in [O0103](O0103-binary-trace.md). The trace commitment precedes the head weights. The ID and the score enter the transcript before drawing those weights. The completed head history and count proof precede the trace mixture.

## Verification

The [checks](../../bench/akita-opening-chain/results/last-decision/all/verify.log) matched every prediction, the route digest, 1,152 histogram digests, 2,304 products, 7,824 local projections and 1,248 registered model inputs. All clients recovered the same 48 trace statements and model opening. Isolated clients 0 and 23 checked these proofs independently. Each rejected five decision changes, fourteen table changes and 214 trace changes. The [independent controls](../../bench/akita-opening-chain/results/last-decision/decision.log) exercised ties, inflated scores, both signs, nonbinary digits and vocabulary padding. The top digit initially lacked its factor 2³⁶. The host check caught this before device testing.

| Recipient data in bytes | Slots 0–15 | Slots 16–23 |
|---|---:|---:|
| Model and local messages | 979,330 | 928,130 |
| Packed trace including 48 proofs | 4,302,066 | 4,246,770 |
| Count proofs | 440,832 | 440,832 |
| Checked side values | 5,216 | 5,216 |
| New score | 8 | 8 |
| Total | 5,727,452 | 5,620,956 |
| Change from O0103 | +19,030 | +19,030 |

The 215-polynomial schedule adds 400 bytes per trace packet before its Akita proof for all 48 layers. The 48 proof lengths sum to 3,611,442 bytes. A single registered proof took 78,734 bytes. Public model registration, request ordering, token IDs and catalogs are separate inputs.

## Cost

On a Secure H100 with 13 CPU threads, the [first attempt](../../bench/akita-opening-chain/results/last-decision/pilot/driver.log) using occurrence batches of eight failed requesting a 16 GiB buffer at layer 5. Five complete traces had been received. Reuse of the stopped Pod succeeded. The [second run](../../bench/akita-opening-chain/results/last-decision/all/h100/completed.json) retained groups of eight on dense layers, six on ordinary routed layers and four on layer 47. No request was omitted. GPU allocation reached 72.269 GB, GPU reservation 82.884 GB and host cgroup usage 245.220 GB. The source read took 38.715 s at 5.996 GB/s with overlapped conversion. Preparation took 42.613 s including the read. Registration reuse took 6.157 s.

| Measured interval in seconds | O0103 | Decision |
|---|---:|---:|
| Exposed trace work | 63.205 | 59.087 |
| Replay through final trace | 191.317 | 185.679 |
| Model opening | 39.155 | 33.597 |
| Replay through proof receipt | 230.677 | 219.398 |
| Entire device worker including checks | 317.166 | 302.854 |

The [last layer](../../bench/akita-opening-chain/results/last-decision/all/h100/sealed.json) incurred 0.085 s of mask generation and 0.292 s for the joint feature and time reduction. The vocabulary forward calculation took 0.121 s. The combined last-layer proof and ordinary reductions including the early head projection took 2.744 s. These intervals overlap or nest. Different hosts, operand sizes and batch widths preclude interpreting the wall-time difference as a speedup due to the decision.

## Scope

There are no externally trusted trace projections at this interface. The result certifies the decision on a bounded committed input under the projection, sumcheck and opening assumptions. A malicious prover could still choose that input independently of the final normalized state. The embedding, residual chain, nonlinearities, attention and correct routing are separate obligations. This experiment gives no complete inference, privacy or Fiat–Shamir security claim.

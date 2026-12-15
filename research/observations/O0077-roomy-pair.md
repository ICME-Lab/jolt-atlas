---
id: O0077
from: [I0223, F1531, F1532, F1533, F1534, F1535, F1539, E01888, E01889, E01891]
keywords: [FlashProve, Akita, routed MoE, independent verification, ordered roles, batched openings, shared transcript, model registration]
---

# Each recipient could check its own full statement after sharing the model opening

On the public 64-position block model from [I0142](../intents/I0142-roomy.md), [seven ordered pairs](../../bench/akita-opening-chain/results/roomy-pair/verified.csv) covered both orders of two 49-prediction requests, lengths 49 and 4, lengths 64 and 1, and the same 49-prediction request twice. The CPU audit compared each vocabulary and bridge digest with its separate reference. It also compared the first digit message with the dense computation. The original model registration survived the joint four-column catalog change.

For the first pair each local verifier used its own 264-byte request, four-byte answer, trusted configuration, 8,393,188 public product bytes and an 81,894-byte core. The core had a one-byte role, a 32-byte peer digest and 81,861 common bytes. The core increased by 2,830 and 2,752 bytes relative to the two individual proofs. Both clients can verify after receiving separate copies of that common part. Sending it only once would require a shared transport.

The [local checks](../../bench/akita-opening-chain/results/roomy-pair/changes.csv) rejected 23 changes per side. The [producer controls](../../bench/akita-opening-chain/results/roomy-pair/regenerated.csv) altered a routed input before reduction on each side. Each failed at its own terminal. Three more pairs on two resident workers reproduced the serial files. The [archived pair](../../bench/akita-opening-chain/research/roomy-pair/README.md) uses the old public products with new cores. It can be replayed one side at a time.

Only the locally recomputed statement is checked. The peer digest is opaque to this client. This experiment does not certify either client's privacy, joint acceptance of the other statement, full noninteractive security or arbitrary shape support.

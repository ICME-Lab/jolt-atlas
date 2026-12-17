---
id: I0594
from: [I0200, I0203, I0587, F1344, F1345, O0056, O0297, E04215]
keywords: [Keccak, CUDA, shuffle, cyclic parity, transcript, active lanes, Akita, H100]
---

# Does cyclic parity still help a complete inference proof?

[The isolated study](../observations/O0056-cyclic-parity.md) used the signed Akita overwrite duplex. [The current author](../../qwen3-proof/device/transcript.cuh) uses that permutation again for an XOR sponge, ordered application challenges and parallel absorption of a large public prefix. The old serial ratio does not predict the cost of these mixed workloads.

Represent each live lane by x + 5y. Show that the physical shuffle offsets realize the two translated pairs and fifth word in [F1344](../Akita/DuplexWork.lean), including wraparound. The spare seven lanes still execute every shuffle and can have different intermediate values. Establish that a live output never depends on them, across all rounds and with different round constants. Compare the two builds on the same H100 with the same nonce search, input and proof layout. Require complete packet equality, independent reader checks and recovery after malformed requests.

[F3974–F3978](../Akita/StateParity.lean) establish the live-state projection with varying round constants. [O0298](../observations/O0298-state-parity.md) measured a 17% reduction in complete time for the strict 1,001-target case with the same packet. Keep the cyclic version.

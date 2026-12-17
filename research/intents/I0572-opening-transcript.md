---
id: I0572
from: [I0001, I0565, I0566, I0567, O0266, O0267, O0269, E04020, E04021]
keywords: [Akita, proof of work, Keccak, duplex rate, GPU, CUDA, recursive opening, fold challenge, nonce search]
---

# What actually serializes the native opening?

A sumcheck round may require a nonce before the next challenge. Even with zero work it needs the challenge from the current state. A long fold message may need many consecutive permutations in one warp. Separate these costs at the actual 149-column opening used in [the split experiment](I0567-split-opening.md).

Preserve both public and proof bytes. Record native work by site, including preview trials. Count absorb and squeeze calls, bytes, and actual permutations, also recording the subset inside work. Time the calls and whole work on the host separately from the two callbacks. Distinguish a full GPU path using a different work policy from a hybrid application on an H100. Use prior device measurements only for the intervals they cover.

[O0272](../observations/O0272-opening-transcript.md) records replay counters and the archival device evidence. The controlled host comparison is [I0574](I0574-slab-device.md).

[The measured split path](../observations/O0275-slab-device.md) places the public calls and searches beside native algebra on the same author. The 32-byte public outputs were a small part of the measured cost.

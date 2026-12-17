---
id: I0597
from: [I0128, I0587, F0517, F3918, F3920, O0301, E04231, E04232]
keywords: [uint16, histogram, shared memory, CUDA, interleaved counts, atomic add, limb overflow, GKR]
---

# Can one 32-bit atomic word record two unrestricted frequency counts?

[The device breakdown](../observations/O0301-phases.md) puts over 26 ms in counting 2³⁰ range words. The author sends the full 65536-key multiplicity vector. Every padded word counts and changing a single frequency changes the transcript. A [split field accumulator](../Akita/DeviceBins.lean) solves a different problem. These weights are integers of one, grouped by equal keys in a warp. Their total mass is bounded by the array extent.

Give each of 256 blocks a disjoint source stripe and output row. At most 2²² words fall in each stripe, so a single hot key can overflow a 16-bit bin 64 times. First consider two independent passes over the same stripe using the top bit of the key. A block then needs 32768 counters of 32 bits. As an alternative read the source once, storing each pair of neighboring bins in the two halves of one 32-bit addition. A low overflow increments the high half and may wrap the whole word in the same operation. Record both overflow counts from the returned old value. Can a barrier and a linear correction recover the exact counts independently of how competing warps were scheduled?

Compare the original global atomics, repeated reads and packed shared updates on the H100. Include adversarial inputs and complete inference packets. Check the public vector, unrelated replays and recovery. A lower shared memory footprint or fewer global updates alone is insufficient to select a method.

[The packed method](../observations/O0302-word-histogram.md) reduced the lead cost with no change to the public table. Both controls remain useful on GPUs with different shared memory budgets or different distributions. The [two-credit correction](../Akita/WordHistogram.lean) uses an upper bound on total items per stripe, with no frequency assumption.

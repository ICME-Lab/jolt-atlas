---
id: I0189
from: [I0001, I0103, I0147, I0150, I0157, I0159, I0168, I0170, I0174, I0183, I0188, F0784, F0794, F0903, F0904, F0906, F0907, F0910, F0913, F0920, F1093, F1101, O0021, O0031, O0033, O0044, O0046]
keywords: [sparse high words, time window, hierarchical bitmap, rank, channel directory, coefficient reuse, residual differences, short slots]
---

# Can a short time window save a complete high-word polynomial?

[O0046](../observations/O0046-slot-axes.md) finds very little capacity gain on long requests from changing the orientation of full slots. Test a different tradeoff by keeping the channel axis intact and making the slot shorter. The same active channel can now need several slots. [HiCOO](https://sc18.supercomputing.org/proceedings/tech_paper/tech_paper_pages/pap511.html) uses local coordinates within occupied blocks. [Roaring](https://arxiv.org/abs/1402.6407) separates high addresses from local occupancy. Here use a hierarchy of byte masks to omit empty regions of the original public directory. A separate mask identifies the occupied time windows of each present channel.

Partition T rows into W consecutive windows of length L = T/W with W a power of two. Keep only the marked (channel, window) vectors, in canonical order. Require every present channel to mark at least one window. A missing window denotes an entire zero vector. A stored window may contain zeros. Use [the previous signed difference proof](I0168-channel-slots.md) when neighboring residual inputs both have this window. Otherwise use the absolute bound. Never use high carry flags as channel masks. Keep the reserved scale slots outside the tested high words.

One linear term has time coefficient B and channel coefficient A. For each active window j contract the channels with A, then pair with the slice B(jL + i). At most W length-L vectors are needed per original term. Their total length is still T. At the final lane point, evaluate B on each slice and give each physical slot its own coefficient. The extra log₂ W bits belong to the slot projection. Only draw them after the shorter time reduction. Explain the treatment of the scale slots, high carries, padding, adjacent differences and the original Akita order.

Compare W from 1 to 32 on the saved high lists. Check directory inversion and canonical parsing. Distinguish the width suggested by these examples from an admissible profile for arbitrary requests. Include the cost of the extra slot coefficients, uncompressed directory size and restored transport. Limit use to the part of the application where the time vector is common to all channels in a single term.

F1170–F1180 prove the rank rules, reindexing of signed differences, scale reads and the two terminal projections. [The measurements](../../bench/akita-opening-chain/results/slot-windows/windows.csv) include the byte masks and repeated channel coefficients. See [the formal statements](../Akita/SlotWindows.lean) and [the axiom audit](../../bench/akita-opening-chain/results/slot-windows/axioms.log).

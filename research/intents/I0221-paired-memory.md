---
id: I0221
from: [I0001, I0152, I0154, I0164, I0186, I0198, I0199, I0200, I0216, I0218, F0722, F0733, F0734, F0829, F0830, F0834, F0835, F0836, F1474, O0028, O0051, O0052, O0071]
keywords: [paired checkpoint, streaming sumcheck, product tree, reconstruction, finite differences, split equality, peak memory, GKR]
---

# Can two comparison points fit the original bottom-layer working space?

[O0071](../observations/O0071-two-point-request.md) reaches the high-water mark between restoring the products of four shifted keys and reconstructing the preceding pairs. For 2²⁸ words with two shifts the four-key products and the once-folded two-key products each occupy 2²⁷ extension values. Allocating their immediate successors overlaps two GiB with one GiB. The final leaf transition already shares both copies.

## Replay a short tile

Apply [streaming and multi-round sumcheck](https://cs.nyu.edu/~zd2131/papers/26-speeding-ccs.pdf#page=8) to the preceding checkpoints. Sixteen words at one public shift give four adjacent four-key products. The first two endpoints are known. Sum the curvature from those four values at each suffix, send it, then expand the same sixteen words directly into their two first-round outputs. No four-key array survives this scan.

The same sixteen words give four corners (A,B,C,D), each an ordered pair of two-key products. Use [F0834 and F0835](../Akita/ProductLeaves.lean) with zero outer shift and these field-valued corners. The underlying shift can vary by tile. The first message is one curvature, and the second uses the first draw in its difference and curvature. Seven weighted statistics suffice. Read the words again only after the two challenges, writing two values per tile. The old coordinate for the second round can be zero or one. Use the same [split equality order](https://jolt.a16zcrypto.com/how/optimizations/eq.html) across the original high copy bit.

## Controls

Compare with the previously materialized transitions in an otherwise identical producer. Keep the same public reader and require every byte to agree. Check both equations independently on deliberately small tiles and non-Boolean shifts. Track the cost of a second pass rather than inferring speed from fewer writes. Measure the entire request as well as its two restored checkpoints. Distinguish the array calculation from the process peak and the device peak. The existing commitments, challenges and their target losses do not depend on a prover memory policy.

## Algebra

[F1509–F1517](../Akita/PairedMemory.lean) give the two checks, reconstruction order and size calculation. The [axioms](../../bench/akita-opening-chain/results/paired-memory/axioms.log) cover all nine proofs. On the largest paired residual proof the restored array and first result together would occupy 1.5 GiB in place of 3 GiB. The actual time, program footprint and overlap with other allocations require independent measurements.

## Full request

[O0075](../observations/O0075-paired-memory.md) checks the entire request under all three policies. The large policy cut the median peak by 1,601,998,144 bytes while preserving every public file. The result is specific to the measured host and producer.

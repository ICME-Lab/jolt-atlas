---
id: I0566
from: [I0001, I0099, I0111, I0154, I0162, I0164, I0198, I0199, I0200, I0203, I0216, I0233, I0238, I0266, I0432, I0559, I0563, I0564, I0565, F0253, F0254, F0256, F1880, F3814, F3815, F3818, F3820, F3821, F3822, O0052, O0055, O0056, O0088, O0264, O0265, E03979, E03980, E03981, E03982]
keywords: [CUDA, H100, vocabulary projection, sampled decision, paired membership, score reduction, GPU benchmark, mixed differences, Akita]
---

# Do the same comparison methods survive CUDA pricing?

The [complete readout](I0565-vocabulary-proof.md) isolates three competing operations. Individual words need a long product tree and very little polynomial work outside it. A dyadic proof needs many fewer products and a new quadratic relation on essentially every raw score. Fixed repairs can reduce irregularity but change the degree and list length. A CPU experiment can check wiring, reproducibility and cost components. The user targets GPU proving. Use a measured comparison with the same decisions, commitments, numerical bounds, order of messages and verification on a RunPod H100 to decide which alternatives merit deeper work.

## Transport without a change of proof

1. Hold the signed matrix on device. Compute each coarse projection with exact integer products and an absolute sum bounded by 2²¹. The measured input coefficients are individually representable in binary32. Use enough significand bits on all products and partial sums, and compare the complete trace through the resulting proof. Use all vocabulary IDs, positions and original signed rescues.
2. For each independent product projection place leaves in the original order with two shifts and one common low label. Use the existing bottom secant correction. At a weighted tree round the old coordinate is x. Form a message from the chosen endpoint and leading coefficient by an equality-weighted sum on the remaining coordinates. The prior pair still removes the first endpoint. Include the special x=0 branch. The same host transcript can consume these aggregates, send the resulting challenge and resume the device fold. Charge every synchronization and the switch to small host arrays. The [on-device duplex](I0200-cuda-leaves.md) is an alternative to that switch.
3. In the direct control contract the pitched score matrix with the product projection's high coefficients, retaining the low 1024 addresses for the joint challenge. For grouped proof put the coefficients of each node at its aligned span and add the sparse corrections. For a pair of triples (x,a,b) and (y,A,B), write d=y−x. Send the same three sums as in the original rounds, omitting the cubic part when its coefficient is constant on that axis.

       x(ax+b),   d(ad+B−b) + 2xd(A−a),   (A−a)d²

   Fold the score, quadratic coefficient and linear coefficient separately, using the final padded tensor order of [F3822](../Akita/VocabularyProof.lean). Position-dependent corrections must be present before summing. The exact read uses the same low challenges. Move the large shared partial contraction of W to the device with the same physical layout.
4. Recompute and check the complete packet using the original reader. Report which layers stay on the host, especially the transcript, exact comparison, selection and the native CPU Akita opening. Include work moved across the boundary. A kernel saving alone does not certify a speedup of a production GPU prover.

## Preserve short coefficients longer

If the cost comes from expanding the score array to extension elements, exploit a common (a,b) on aligned spans. Before the first k challenges compute the short grid at coordinates 0, 1 and the leading coefficient. For a multilinear X the leading coefficient is its difference. For aX²+bX the leading coefficient is a times the squared difference. Once a difference has been taken, all remaining leading and endpoint operations apply only to the square. With any previously drawn coordinates r, restore each quadratic with weights 1−r, r and r(r−1). This gives two unweighted Boolean-sum samples per round. For round j the sample for a fixed coordinate sums the remaining high bits. It requires 2·3ʲ short moments. Across k rounds the total is 3ᵏ−1. Accumulate over the aligned owner before applying its weight. A short group can still use individual folded cells until both paths rejoin. Compare to the [integer Gram](I0162-energy-window.md) and [short product leaf](I0199-short-rebuild.md) in the actual shape. A larger k trades memory for registers and work.

Measure a direct fused kernel first. If synchronization or a CPU path dominates, revisit that component instead of inferring any threshold from the Mac. Keep individual method rankings conditional on the measured schedule and the amount of device coverage.

[O0267](../observations/O0267-cuda-readout.md) located a reversal at 512 positions. The direct proof retains its packet size advantage, and it is still close at short lengths. Both large root operations remain on the CPU. [I0567](I0567-split-opening.md) tests sharing the row halves and packing both response digits before further score-kernel work.

The [second comparison](../observations/O0269-split-opening.md) includes the much faster model callbacks. At 512 targets each direct application interval was still longer than each dyadic one after removing the native opening. The complete timing ranges overlap. Retain the smaller direct proof as a separate candidate and remeasure if the expensive host packing and projection change.

---
id: I0579
from: [I0001, I0053, I0103, I0114, I0265, I0559, I0565, I0566, I0567, I0576, I0577, I0578, F0288, F0289, F0384, F0385, F3823, F3824, F3826, F3827, F3860, O0269, O0275, O0276, O0277, E03989, E04068]
keywords: [Qwen3-0.6B, signed byte, point correction, Akita, retained halves, common model opening, single digit, CUDA, vocabulary]
---

# Does one source digit speed up the proof of the same vocabulary decisions?

The vocabulary in [once24](I0543-short-prefix.md) has 151936 rows of 1024 signed Q10 words and a zero tail to 149 tiles. Keep the same logical W in reconstruction, radius tests and all operations from [the public readout](I0565-vocabulary-proof.md). Test an old [exception proposal](I0053-weight-digits.md) at this complete readout boundary. Earlier layers remain open. This experiment does not time proving the attention output matrix.

## Fix the same logical model before drawing

For b=8 or 10 let W=S+2ᵇK with S the centered residue. Require an authenticated strictly increasing list of live flattened positions and nonzero signed multipliers for K. Check completeness and the original model at registration. Include all of this data, the pinned catalog, public metadata and committed S in the model identity. Include them in the application challenge derivation. A reader can reuse this public registration. Its extra storage and information about the weights are real costs. The original two-digit [control](I0567-split-opening.md) keeps its own identity and reader.

Every leading score test and sumcheck still uses W. At the common point (channel c, row p) first check the proof's logical W claims. Convert those claims to S for Akita by subtracting

    2ᵇ Σₑ Kₑ p(rowₑ) c(channelₑ)

in each tile. Evaluate this only with the already fixed list. This order preserves the ordinary nonlinear decisions. There is no probabilistic assumption about the sizes of the corrections. Apply no rounding between terms.

## Keep the halves even when the ring is narrower than a channel row

Within each half hold the high row bit constant and project the other nine row bits. For a 256-coefficient ring write a channel as (a,j,k) with a the upper two bits, j the retained coefficient index and k the low packing bits. After the application has taken its logical row vector, subtract the correction at each retained row projection with the nine-bit weight. At fixed j contract both a and k. Their weights come from nonadjacent parts of the channel point. This restores the exact packing partials for S. A missing axis, a correction at the wrong point or mixing the two halves before packing can give different results. Zero and one challenges are legal.

For the sparse response, expand actual signs at their actual multiplicities in the 256-coefficient ring. At most 298 blocks with mass at most 53 and absolute value at most 512 yield a centered sum of magnitude at most 8086528. A scalar i32 lane suffices for the entire accumulation. Compare both calls against the original source kernel at the same challenges, including retries. Retain the standard recursive backend, setup and verification. Account for cold registration, the warm interval, communication, verification and policy replay. A timing decision requires paired CUDA results.

[F3873–F3877](../Akita/ShortSource.lean) and the [axiom audit](../../bench/akita-opening-chain/results/short-source/axioms.log) check the signed byte over the observed interval, the correction to each logical claim, the additional position axes, the signed displacement and the 23-bit magnitude bound. Actual source and request validation remain separate.

[O0280](../observations/O0280-short-source.md) finds a benefit from both single-digit choices on a cold author. The signed byte had more paired warm wins against the control and the only public point list. Retain the no-list 10-bit alternative. Reassess all widths on a combined model group where the schedule can change.

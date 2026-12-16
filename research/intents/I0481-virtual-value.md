---
id: I0481
from: [I0001, I0150, I0412, I0435, I0436, I0443, I0471, I0476, I0477, I0478, I0479, I0480, F2962, F2966, F3264, F3273, F3277, F3280, F3283, O0190, O0192, O0193, O0194, E03402, E03403, E03405, E03411, E03419]
keywords: [virtual value, delayed rounding, common mass, Q12, output projection, bilinear divisibility, dual lattice, attention, guarded pair]
---

# How much attention precision is worth a value witness?

After [moving the projection radius](I0478-gram-cap.md) and [coupling exact remainders](I0480-guarded-pair.md), try removing the V witness altogether. Hold the row inputs and scores fixed first. The comparison trades precision between three independent numerical choices, the total mass R of attention, the V weight grid and the O weight grid.

## One final rounding

Let Yⱼ denote the integer normalized hidden vector with units scaled by u/32. A query head h reads a value matrix V from its group. Let Oₕ be the output weight segment in one output direction and wₕⱼ the nonnegative integer weights of [I0435](I0435-common-mass.md), with total R in each head. For scale factors v,o and integer d>0, set

    A = Σₕⱼ wₕⱼ Oₕᵀ V Yⱼ,   N = A/d,
    D = R v o u/(32d),   update = floor((N+floor(D/2))/D).

The scales refer to the weight codes, prior to integer rounding. Require positive integral D. With d=1 take Q12 for both matrices and u=32 in the first 23 layers, u=16 afterward. For R=2¹⁶ and 2¹⁷ respectively, D is a constant 2⁴⁰. All query and key energies are covered by the corresponding [radius certificate](../observations/O0192-gram-cap.md). Recheck the combined V/O bound including the two changes in u. A constant denominator does not make the score lookup identical in every layer. The two chosen mass columns have different thresholds, weights and sentinels.

## What a paired weight code permits

A joint lattice construction can use larger v o at fixed D. For each input column and corresponding output segment require d to divide their scalar product. If all three squared norms of the two vectors and their sum are multiples of 2d, polarization suffices. It is also possible to check the products themselves at registration. For d=2 use the [norm-four code](I0477-norm-lattice.md) on both sides. For d=4 use the norm-eight code on both. For either choice, also check the other output segment of each shared V. The whole numerator is then divisible by d for any integer inputs. Multiply the field read by d⁻¹ and use the signed lift with a bound only on N, evaluated using the divided registered products. F3286–F3289 cover the deterministic implications, including GQA with repeated copies of one matrix. A machine evaluation of A requires its own intermediate bounds.

## Implications for the proof

At a terminal, project the output weights using the actual channel direction. Each head now has its own vector Oₕ. Contract VᵀOₕ and project each input against that direction. F3287 gives the same weighted sum. When using a diagonal correction, subtract the projected current value from every projected value in its row as in [I0436](I0436-virtual-mass.md). Authenticate both matrix reads. Materializing a model of all pairwise products would change registration size and has no place in this count.

For 1024 physical V and 1024 O coordinates per position, a separately rounded V at 65437 with a weakly opened quotient uses 1024 early V digits and 1024 residual tests, plus high corrections. A two-word O remainder adds 1024 early digits and 2048 range occurrences. The 40-bit virtual construction uses 1536 early digits and 2560 occurrences total, saving 512 of each per position and layer. The 32-bit virtual construction uses 1024 early digits and 2048 occurrences. Charge early packing, the edge directory, unchanged state tests, threshold checks, both model projections and any additional mass columns. These counts exclude padding and are independent of actual runtime.

[The fixed experiment](../observations/O0195-virtual-value.md) favors keeping Q12 for the virtual rule at 40 bits. The smallest local error was a separately rounded V with finer registered weights. The 32-bit combinations tested were less accurate. Take the first two forward to a full-history comparison with the reference checkpoint and count any failed ranges. The [proofs](../Akita/VirtualValue.lean) and [axiom report](../../bench/akita-opening-chain/results/virtual-value/axioms.log) do not cover model accuracy or application extraction.

[Reopening the small scale](../observations/O0244-level-value.md) improves the lowest local relative error of the direct V/O rule at E=30 from 1.753% to 0.181%. The extra digits have different effects on precision and on opening cost. Keep the rounded alternative for shorter scales and compare [one threshold for all refinements](I0534-level-value.md) on full histories.

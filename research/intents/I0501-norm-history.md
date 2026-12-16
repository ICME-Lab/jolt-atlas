---
id: I0501
from: [I0001, I0147, I0161, I0432, I0435, I0470, I0471, I0478, I0479, I0492, I0500, F3225, F3226, F3227, F3228, F3229, F3230, F3232, F3233, F3271, F3273, F3386, F3388, O0170, O0187, O0188, O0204, O0211, E03349, E03354, E03539, E03544, E03545]
keywords: [RMSNorm, Euclidean error, energy switch, nonadjacent form, gated correction, causal bound, fixed target logits, canonical digit]
---

# Which rows actually require the canonical split?

The [single-word normalizer](I0471-small-norm.md) corrects the high part separately to limit the error of each channel. The downstream [Gram argument](I0478-gram-cap.md) consumes an error vector of norm at most 64. Keep the latter budget and design a different, deterministic integer procedure. Use the same complete inputs and required predictions to test whether the change is acceptable.

## A row rule

Use Q10 gains g, radius 0<u≤32, S=ΣX², q=65437 and r=2u·q/√(4S+4295). Write vᵢ=Xᵢ r gᵢ/q. Construct Aᵢ approximating r gᵢ as in F3225–F3226. For dense slopes e=20495/40960 bounds the absolute coefficient error. For nonadjacent signed powers with total digit mass at most five use e=5/2. Keep the old gain bound 196608 and verify the signed mass at registration for the latter.

Choose one of two numerators from certified S before recovering the quotient.

- For e² S≤(48q)² use Nᵢ=AᵢXᵢ. The exact largest integer S is 1578516837212 for the signed rule and 39405177363940 for the dense rule. This branch depends only on recomposed X. The physical low digit can remain noncanonical.
- Otherwise require the canonical split Xᵢ=Lᵢ+65536Hᵢ as in [the group test](I0500-group-energy.md) or through direct signed checks. Use Nᵢ=AᵢLᵢ+round(65536Hᵢ r gᵢ), with the same exact integer root convention as F3224. A zero H needs no offset.

Both branches set Yᵢ=floor((Nᵢ+32718)/q). Correctness of the selection is part of the model claim. With public certified S the verifier determines the branch without advice. With hidden energies prove the comparison and link its result to both the split requirement and the numerator. The choice of the partition for a corrected row does not affect Y.

## Why this suffices

On the first branch Σ(Nᵢ−qvᵢ)²≤e²S. On the second every coordinate error before division is at most 32768·5/2+1/2, so on 1024 channels both branches have norm at most 48q. Since |vᵢ|≤32·196608 the same strict bound |Nᵢ|<420000000000 used by F3230 holds before extraction. Apply the original small-prime residual and [weak opening argument](I0473-weak-checkpoint.md) with its short-product, orbit, range and checkpoint hypotheses. The quotient then has Euclidean rounding error at most 16 in the units of v. Triangle inequality gives the required 64. The [five formal statements](../Akita/NormHistory.lean) use the equivalent weighted square bound and [standard axioms](../../bench/akita-opening-chain/results/norm-history/axioms.log).

This procedure still needs an independent lift of X and its true energy before the rule is applied. The [loose filter](I0492-low-energy.md) and sparse guards are one option at the original limits. A sufficiently bounded previous update could be cheaper. Require the signed high and adjacent state bounds wherever later arithmetic depends on them. Normalize all positions, including prefill, and compare the 64 complete fixed histories with the original, large-prime, fully corrected and fully plain controls. A scalar error estimate alone does not decide answer quality or proving time.

On [the three propagated families](../observations/O0224-norm-history.md) at most 3264 of 1308492 rows use the correction. This leaves a canonical split on those rows. The [bounded scale](I0513-bounded-scale.md) replaces it by a public divisor and possible displacements. Compare the proof work and supplied-target quality together.

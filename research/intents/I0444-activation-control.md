---
id: I0444
from: [I0436, I0443, O0169, F0058, F3018, F3019, F3021, F3022, F3023, F3025, E03128, E03132, E03135, E03136]
keywords: [activation control, integer lift, exact GEMM, diagonal scaling, compressed key, completeness, input envelope]
---

# Does a cheaper activation control admit the same inputs as the virtual MLP?

The [proposed comparison](I0443-virtual-swiglu.md) has a strong alternative. Commit just the activation A and test membership of (G,A) using one random coefficient θ. Compute G, U and the random output projection virtually in both arms. The two approaches use the same output claims and should accept the same honest integers, even when those integers differ substantially from previously observed values.

## Boundaries

Use the diagonal C clearing in [F3028](../Akita/ActivationControl.lean) for the Gate and Up dot products. For the v16 scale take C=512, L=2064, cᵢ=2^preᵢ, rᵢ=C/cᵢ and include the column's post factors in w. For a nonnegative bound M the strict squared comparison with (M+1)² permits the exact integer floor. Apply the same proof to absolute values to bound intermediate sums. The [certificates](../observations/O0169-virtual-mlp.md) and the per-row checks are necessary. The raw product magnitude is at most 2^47 under a 2^32 Up envelope and a 2^15 activation cap. At the Down contraction the two pieces split at 23 bits have absolute sum below 2^53 (F3031). This supports exact binary64 accumulation of integral products with ordinary summation. Check any implementation using reduced precision or nontrivial pre-additions separately.

For |Y|≤2^62 and S=2^32, require |y|≤2^30. Then Y ≡ Sy + a + 65536b − S/2 (mod 2⁶⁴−59), with a,b in [0,65536), forces precisely the specified nearest quotient, ties toward positive infinity, and its two remainder limbs. Both lifted integers lie within 2^62+2^31 and twice that is below the modulus. F3026 and F3027 show uniqueness and completeness. Both signs can need the endpoint of this interval in this envelope, independently of its attainability for a particular model. E03136 reaches 146420405 on the registered model, already ruling out the earlier 2^23 cutoff.

## Activation control

At one fixed real occurrence with an incorrect pair, each supported table entry accounts for at most one θ by F3029. The union bound is M/|E| over M entries of a dictionary fixed before the uniform extension-field draw. Pad using fixed dummy pairs and omit padded occurrences. A missing compressed key has positive multiplicity below the characteristic, then the ordinary rational checks apply. Charge their separate singularity and polynomial test terms, the range, projection and sumcheck tests, PCS and Fiat–Shamir assumptions. The virtual arm uses the independent affine shift of I0443. It requires no compression of an activation column.

A−1 fits the signed source through +32768. At the Boolean grid subtract Σw from the Down projection and θΣp from the activation part of each key terminal, with p including the active mask. F3030 permits their random linear combination as a single opening functional. This is one witness per active hidden cell in the control. At aligned dimensions the virtual arm removes N activation scalars and replaces 2M count limbs by 8M extension limbs. The difference N−6M excludes layout, padding, auxiliary reductions, opening costs and the two sides' common work. Check the actual planner and native timings.

[Lean checks](../../bench/akita-opening-chain/results/activation-control/axioms.log) cover these identities under the indicated assumptions. The executable, full interactive soundness and linkage to the rest of inference remain independent obligations.

## Current assessment

The [matched native comparison](../observations/O0173-swiglu-proof.md) leaves the activation-only mode the cheaper reader in both dictionaries, with little difference in packet size at a fixed geometry. Its linear reduction work and higher memory account for much of its cost at the author. Retain it as the control for changes to the terminal projections. Further improvements should price every producer and consumer of the claims.

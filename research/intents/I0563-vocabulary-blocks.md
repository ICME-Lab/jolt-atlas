---
id: I0563
from: [I0001, I0085, I0099, I0162, I0204, I0278, I0432, I0485, I0486, I0502, I0559, I0560, F1880, F1884, F1885, F3301, F3302, F3303, F3304, F3306, F3776, F3777, F3778, F3779, F3784, O0197, O0198, O0212, O0261, E03935, E03941, E03954, E03958]
keywords: [Qwen3-0.6B, vocabulary projection, triangular number, coarse query, public ceiling, sampled output, aligned block, sparse exceptions, Akita]
---

# Can whole blocks of vocabulary scores share a single range proof?

The [policy replay](../observations/O0261-connected-claim.md) rarely needs twenty scores. Proving that all outsiders lose is still expensive. Keep the same positions, scores and winning decisions. Move the [attention tail test](I0278-moment-tail.md) to the residuals of the [coarse query](I0485-coarse-winner.md).

For each once24 row y=γH and each registered vocabulary word Wᵢ, the signed raw projection is Wᵢ·y. Let Rᵢ=ceil‖Wᵢ‖. A selected prefix with last rounded value z, last token w and any tighter ceiling u requires each outsider to have raw score at most

    Tᵢ = 2²⁰ min(u,z−[i<w]) + 2¹⁹−1.

Use the uniform stricter T=2²⁰ min(u,z−1)+2¹⁹−1 for ordinary comparisons. At every exceptional ID restore the correct Tᵢ. Check leader scores exactly against their own intervals and the ordered list. Count all exact products including every leader. Use the entire vocabulary in every dense comparison including any known embedding. Insist on a shared model registration and on the query from the true final direction.

## Ordinary and grouped sites

Choose s>0, an auxiliary integer q, and e with ‖y−sq‖≤se. The prover can choose q by nearest coordinate rounding and e by the exact integer ceiling. Check the distance at the actual bound for the new final grid. Put

    rᵢ = floor(T/s) − eRᵢ − Wᵢ·q.

An ordinary leaf uses the signed displacement of F3303. Charge negative displacements with an extra exact comparison unless the entry is already a leader. Positive displacements need no exact comparison. Keep all displacements in a bound list. For an aligned block F, a public center c per target, 0≤c≤65535 and H(x)=x(x−1)/2, an alternative test has slack

    H(−1−c)−1−Σᵢ∈F H(rᵢ−c).

A nonnegative slack covers the block. It fits two 16-bit words. Lift the modular equality under the certified bounds before using F1884. This route permits one representation per block or a public dyadic partition into such blocks and ordinary leaves. The other proof costs include the choice bits, slack decomposition, base-to-field reductions, occurrence weights, signed q, e and Gram claims, sparse reads, verification and padding. A high membership count alone does not imply the winner.

## Comparison

Compare full twenty, the shortest decision under the ranking-only cap, and the shortest under the derived cap. For each response row test multiple scales on the same projected words. Compare a full linear test, fixed block sizes and dyadic refinement. A fair decomposition includes the second moment on every covered score and the exact products at the negative exceptions. Keep the public leakage visible. Any label put in a private table instead would require an authenticated lookup and its own measurement.

[F3802–F3807](../Akita/VocabularyBlocks.lean) and the [axiom audit](../../bench/akita-opening-chain/results/vocabulary-blocks/axioms.log) establish the conditional gained-row bound, residual lift, small projection bound, grouped implication and honest refinement, and join direct and grouped checks to the ordered ceiling. F3807 keeps every ID in the statement, even for a one-entry prefix. Supply the actual signed intervals and prefix binding before invoking these implications.

The [full screen](../observations/O0264-vocabulary-blocks.md) favors a shorter prefix with a derived cap on this sample. Adaptive moments reduce word tests but keep essentially all square sites. A viable replacement should exploit the layout of the moment and the sparse corrections together.

[Local affine repair](../observations/O0265-vocabulary-repair.md) keeps one moment per aligned block with a public correction list. A reduction benchmark must also account for the adaptive alternative's irregular occurrence weights.

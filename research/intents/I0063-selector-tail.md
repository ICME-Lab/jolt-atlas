---
id: I0063
from: [I0005, I0009, I0019, I0037, I0050, I0062, F0045, F0046, F0047, F0048]
keywords: [selector tables, radix-8 decomposition, exponential tail bound, sparse sampling, rejection probability, Shout, one-hot selectors]
---

# Can the new layout fit selector responses into 3 radix-8 digits?

Use [sampling without rejection](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-challenges/src/sampler/stream.rs). Draw independently after fixing the same table. The 31 terms of absolute value 1 have free signs, and their positions range over 2⁹⁸ of all subsets of size 31 from 128 positions. Any given position occurs with probability at most binom(127,30) / 2⁹⁸ < 3/8. We need neither independence between positions nor equal probabilities for every possible subset.

Let k count the terms contributing to one output coefficient in 1 block. The I0062 layout gives k ≤ 8 with expectation at most 3. Negacyclic sign reversal preserves free signs. Since each term contributes ±1, the conditional expectation of the exponential with base 5/4 is (41/40)^k. For k from 0 to 8 this is at most 1 + 11 k / 400. Hence the bound per block is 433/400.

This argument concerns the probability that an honest prover fits the digits. Treat the probability of rejecting a false claim separately. When all groups share one nonce, groups other than selector tables must also fit their digits.

## Guarantees obtained

Combine the [proof from support counting to joint probability](../Akita/Orbit.lean) with the [connection to the layout](../Akita/Selector.lean). At most 256 blocks contribute to any coefficient. For the 17 tables totaling 17 × 2,048 × 1,024 = 35,651,584 coefficients, the fraction of single draws in which any absolute value reaches 220 or more is bounded by

```
2 × 35,651,584 × (433 / 400)^256 × (4 / 5)^220
≈ 0.000022205 < 1 / 32768
```

We assume no independence among evaluation points or among output coefficients. We require the table to be fixed in advance, at least 2⁹⁸ equiprobable indices selecting distinct position sets, free signs, and independence across blocks. This does not directly apply to sampling conditioned on norms. The count fixes a valid input. Equivalence with the actual transcript implementation needs separate verification.

The [interval representable with 3 digits](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-params/src/sis/decomposition_digits.rs) is [−292,219]. We counted absolute values of 220 or more on both sides as failures. Going from 4 digits to 3 reduces the [difference bound for the inner matrix](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-params/src/sis/norm_bound.rs) per chunk from 4 × 31 × 4095 = 507,780 to 4 × 31 × 511 = 63,364. Both corresponding rows of degree 1,024 and rank 1 in the [existing fp64 table](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-params/src/sis/generated_sis_table/q64.rs) allow width 2,048. At degree 512 and rank 1 the latter limit is 862, giving no basis for halving the degree at unchanged width.

## Cost breakdown

Within the [first-stage length](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-params/src/witness.rs), selector response Z drops from 142,606,336 to 106,954,752 digits per layer. At 3 tightly packed bits per digit, the reduction is 12.75 MiB. This corresponds to 11.83–12.35% of the original first-stage output of 288,774,144 to 301,314,048 digits. We cannot translate this into peak memory use including padding in subsequent stages, other groups, and work buffers.

The change eliminates generation, writing, and subsequent processing of the highest response digit. The original Shout, index reads, signed additions of 31 terms at a time, opening partial evaluations E, and inner hints T remain. Computing monomial positions, write locality, and changing later layouts may add costs. Compatibility of the new schedule with the rules and GPU performance remain unverified.

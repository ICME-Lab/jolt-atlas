---
id: I0176
from: [I0001, I0113, I0120, I0143, I0171, I0173, I0174, O0037, O0038]
keywords: [Akita, verifier memory, public setup, setup contribution, deferred verification, page, bounded working set, sparse lanes, SHAKE256]
---

# Can the verifier evaluate every setup claim directly from bounded pages?

[O0038](../observations/O0038-terminal-weights.md) suggests that one large direct prefix will eventually dominate memory even after all other tables are released. For the six-group p1001 schedule, the ordinary verifier requires 41,091,072 base elements, of which the F/H compression maps need at most 65,536. The terminal transform requires a prefix of 98,304. These maxima do not add. The other direct uses are linear functionals. Can we verify the original proof without a persistent file or prover-supplied setup answers?

## Existing interface

[Akita's recursive verifier](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/recursion.md) can export the setup claims of a nonterminal level. [Its compiled queries](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-types/src/setup_claims/query/compilation.rs) provide lane-sparse factors for each direct contribution. [The range sampler](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-types/src/proof/setup/range.rs) starts each touched page at the correct rejection-sampling boundary. Keep the exact field, domain, setup seed, compression maps, terminal matrix, schedule and all transcript checks.

The pinned [prepared terminal artifact](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-types/src/ntt_cache/prepared_artifact.rs#L143-L157) is specific to scalar Q128. For fp64 investigate a local constructor in an isolated copy. Compute the transform from the seed locally and retain no advice input. Use the original verifier as an independent control. Never allow an unresolved claim to count as acceptance.

## Work to compare

Let a compiled term have coefficients c, index weights w, lane a and stride l. Its contribution is

    Σᵢ wᵢ Σⱼ cⱼ M[d(li+a)+j].

For a common inner width d, regroup the sum by pages of complete rows of M. Keep the global lane offset when a page starts in the middle of a stride. Omit only a certified zero suffix. Generate each touched page once per query. Assess both the working set and extra sampling over all recursive queries. The preceding prefix may be read many times, and large tables of index weights could replace the discarded matrix.

Require ordered equality between all exported obligations and the locally evaluated queries and answers. Enforce the schedule's expected count and the transcript end check. Compare independently sampled pages and all answers to a full direct verifier, including a last partial page, nontrivial lane strides, invalid statements and modified openings. A page-local proof of equality concerns finite sums. Cryptographic binding still rests on Akita and the application transcript.

## Result

[O0044](../observations/O0044-verifier-peaks.md) measures both the repeated public sampling and the footprint in the last opening. [The ordered comparison](../../bench/akita-opening-chain/results/public-pages/claims.csv) covers each level. A fresh stock process also verifies the packets.

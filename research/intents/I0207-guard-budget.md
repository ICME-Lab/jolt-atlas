---
id: I0207
from: [I0001, I0107, I0130, I0179, I0195, I0201, I0202, I0203, I0205, I0206, F0311, F1191, F1333, F1342, F1343, F1381, F1395, F1400, O0057, O0060]
keywords: [Akita, work allocation, Fiat-Shamir, query budget, verifier completion, transcript grinding, GPU latency, fold challenge]
---

# Where does an extra bit of work still buy a stronger bound?

Keep the actual production Akita policy for the six-group opening. Read its [grinding plan](https://github.com/LayerZero-Labs/akita/blob/main/specs/transcript-grinding.md) and check the proof against the pinned plan. Count field sites, sparse challenge groups and bounded fold-response searches separately. Do not reinterpret the nominal field capacity as security. Use [Jolt's query pricing](https://jolt.a16zcrypto.com/how/fiat-shamir.html) and [Akita Theorem 10.17 and Remark 10.18](https://opencryptology.org/2026/1983/text#page-78) as prior work.

## Two different objectives

For a local conditional loss dⱼ and work wⱼ let aⱼ = dⱼ/(q·2ʷʲ). For a single fresh ideal query, minimize work subject to max aⱼ ≤ 2⁻ᵇ. For a bound on extra prover queries H plus one possible verifier replay, compare with Σ aⱼ + H·max aⱼ. The maximum and the sum need different allocations. Include actual nonce lengths and cap the price of serial synchronizations. The H queries include the successful attempts for work words if performed by the prover. An H that would not even pay for honest work is useful only as a sensitivity point.

How much does the actual Akita opening consume if its own schedule stays unchanged? How much of the remaining allowance goes to the two large application comparisons? At what point does adding work just there become inefficient? Compare whole integer prices using exact rational thresholds. Account for the codec and any application events left without a proved degree separately. A cost envelope with assumed losses is useful for choosing experiments, subject to explicit replacement by proofs. Exclude any claim of a full noninteractive security theorem.

## Conditions

Assume a public profile, consistent candidates at each cut and fresh independent random oracle outputs for the priced addresses. An address that bundles several consecutive squeezes must bind them to the same prefix and nonce. The same coin reused by distinct checks can have more than one bad set. Charges for unrelated experiments cannot automatically be combined by taking their maximum. The new [interactive cut argument](I0206-cut-path.md) does not automatically discount adaptive prover addresses in the ledger. Preserve the harder accounting where the reduction calls for it.

## Conditional result

[GuardBudget.lean](../Akita/GuardBudget.lean) proves F1402–F1418. Even continuous prices with peak M bounding each dᵢ/2ʷⁱ have M Σᵢ 2ʷⁱ ≥ Σᵢ dᵢ. The two original comparisons are close enough that integral bits raise this lower bound to twice 254,803,968. This already exceeds q/2¹⁰⁰. Thus increasing those two prices cannot certify 100 bits by this maximum-based calculation with H at least their total mean trial count. This is a limitation of a particular upper bound. It neither computes an attack probability nor rules out different extraction analyses.

[O0062](../observations/O0062-opening-prices.md) isolates the price of one real PCS opening. The [allocation table](../../bench/akita-opening-chain/results/guard-budget/rates.csv) includes nominal prices from 100 to 128. The half-size rows change only degrees. They do not account for the changed commitment or the extra reductions. Reducing those degrees while keeping the main GPU work fixed warrants a separate construction.

[O0065](../observations/O0065-priced-replay.md) records four actual proofs with conditional prices, matching receipts and negative checks. The two large predicates dominate expected candidate counts. The numerous small predicates change the serial scheduling problem.

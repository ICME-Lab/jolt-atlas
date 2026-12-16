---
id: O0173
from: [I0001, I0432, I0443, I0444, F3020, F3021, F3022, F3023, F3024, F3025, F3026, F3027, F3028, F3029, F3030, F3031, O0169, O0170, O0171, E03131, E03132, E03136, E03138, E03139, E03140, E03149, E03152, E03154, E03161, E03176, E03183, E03189]
keywords: [SwiGLU, Akita, Qwen3-0.6B, weighted histogram, feed forward, activation, verifier cost, independent replay, fixed workload]
---

# Keeping all expanded FFN activations virtual saved author time and memory

Use the [v16 integer arithmetic](O0170-swiglu-quality.md) and [registered model](../../bench/akita-opening-chain/results/swiglu-proof/registration.csv) from the original Qwen3-0.6B checkpoint. Each proof covers all 28 FFNs at the same 163–626 live rows of one request, using 22,956 input rows and 1,974,583,296 hidden occurrences across 64 requests. Keep all the prefill and every prediction required for [the 17,375 supplied targets](../../bench/akita-opening-chain/results/answer-proof/fixed.csv). The inputs H and Down outputs Y of each FFN are public. This statement does not prove their connection to embeddings, attention, residuals, logits or choices. All 64 pairs are included regardless of reference agreement.

Both methods eliminate the expanded Up and product sources. The [activation control](../intents/I0444-activation-control.md) stores the activation shifted by one and uses a two-limb count per address. The [virtual method](../intents/I0443-virtual-swiglu.md) eliminates it at the cost of eight limbs for a weighted histogram. Both commit the high output remainder and check both of its limbs. [The replay and analysis](../../bench/akita-opening-chain/research/swiglu-proof/README.md) use native Akita on an Apple M3 Pro with four Rayon workers, macOS process accounting and a separate verifier. Time the methods together in alternating order by full request. Reverse the order at 20e. Run the two dictionary sweeps successively with other research compute jobs inactive. Machine load, run order and thermal drift can still affect these local measurements.

## Primary comparison

The 2²¹ dictionary assigns 7/8 of its rows to the center. The following entries are means. The intervals are pointwise 95% paired request bootstrap estimates of the ratio of means, using 30,000 draws. RSS is the maximum resident set size in decimal GB per process.

| Metric | Virtual | Activation | Ratio [interval] |
|---|---:|---:|---:|
| Warm author including witness, s | 3.5161 | 4.1866 | 0.840 [0.828, 0.850] |
| Warm minus witness preparation, s | 2.7606 | 3.3703 | 0.819 [0.806, 0.830] |
| Author process wall, s | 4.2915 | 4.9708 | 0.863 [0.852, 0.873] |
| Author peak RSS, GB | 1.640 | 3.344 | 0.490 [0.472, 0.509] |
| Warm verifier, s | 0.9360 | 0.7214 | 1.297 [1.289, 1.305] |
| Verifier process wall, s | 1.7025 | 1.4896 | 1.143 [1.138, 1.148] |
| Packet plus side, bytes | 1,163,552 | 1,163,600 | 0.99996 [0.99993, 0.99999] |

All 64 virtual author warm times, process times and memory peaks were smaller. All 64 verifier warm times were larger. The author time ratios were 0.833, 0.842 and 0.836 for the 14, 44 and six requests padded to 256, 512 and 1024 rows. The maximum RSS over the requests was 2.162 vs 5.770 GB. A verifier still needs the public tensors and registration. Each process spent about 0.75 s reading and checking inputs outside the warm interval.

The largest reduction was in linear work, 0.5069 to 0.0648 s. Early commitment went from 0.1077 to 0.0333 s but building the weighted histogram took 0.1571 vs 0.0339 s. The occurrence tree stayed large at 1.6720 vs 1.6575 s. The virtual verifier spent 0.8119 vs 0.4066 s on endpoints including the additional Up contractions. The additional verifier work would dominate the author savings at four independent warm readers for one proof in this replay. Reuse of public projections could change this balance.

[Catalogs](../../bench/akita-opening-chain/results/swiglu-proof/plans-21.csv), [author times](../../bench/akita-opening-chain/results/swiglu-proof/prove-21.csv), [verifier times](../../bench/akita-opening-chain/results/swiglu-proof/verify-21.csv), [components](../../bench/akita-opening-chain/results/swiglu-proof/means-21.csv) and [paired comparisons](../../bench/akita-opening-chain/results/swiglu-proof/paired-21.csv).

## Smaller dictionary

In the initial 7/8 dense 2²⁰ layout, 22 of the 64 requests overflowed. The alternative 20e geometry reserves 7/16 for the center. The additional 589,824 available exception slots suffice on this panel.

| Metric | Virtual | Activation | Ratio [interval] |
|---|---:|---:|---:|
| Warm author including witness, s | 3.3340 | 3.9937 | 0.835 [0.831, 0.838] |
| Warm minus witness preparation, s | 2.6004 | 3.2185 | 0.808 [0.804, 0.812] |
| Author process wall, s | 4.0986 | 4.7631 | 0.861 [0.857, 0.864] |
| Author peak RSS, GB | 1.529 | 3.298 | 0.464 [0.448, 0.480] |
| Warm verifier, s | 0.9174 | 0.7029 | 1.305 [1.297, 1.311] |
| Verifier process wall, s | 1.6755 | 1.4624 | 1.146 [1.142, 1.149] |
| Packet plus side, bytes | 2,967,813 | 2,968,361 | 0.99982 [0.99974, 0.99989] |

This is the lowest observed average author time for each mode. The side file rises from 309,362 to 2,114,128 bytes on average. The effect of switching dictionaries on time is confounded with measurement period. Keep 2²¹ for the smaller packet. [Catalogs](../../bench/akita-opening-chain/results/swiglu-proof/plans-20.csv), [author](../../bench/akita-opening-chain/results/swiglu-proof/prove-20e.csv), [verifier](../../bench/akita-opening-chain/results/swiglu-proof/verify-20e.csv), [components](../../bench/akita-opening-chain/results/swiglu-proof/means-20e.csv) and [paired comparisons](../../bench/akita-opening-chain/results/swiglu-proof/paired-20e.csv).

## Scope of the checks

Nine development tests passed. On the signed five-pattern 137-row challenge over the full registered matrices the integer reference reached |Y|=146420405. Both modes and all three geometries passed the honest author, verifier and restoration cases. They rejected all 154 deliberately changed cases, including catalog, statement, input radius, output, mode, sum, balanced counts, exception list, commitments, reductions, opening and frame boundaries. [20](../../bench/akita-opening-chain/results/swiglu-proof/checks-20.csv), [20e](../../bench/akita-opening-chain/results/swiglu-proof/checks-20e.csv) and [21](../../bench/akita-opening-chain/results/swiglu-proof/checks-21.csv) list the cases.

These are controls at a common integer function. The [generated development results](O0171-generated-swiglu.md) leave its acceptability unresolved. A faster proof at a fixed function provides no advantage over the reference until the task requirement is also met. The timings exclude registration, public boundary generation and all other inference operators. Neither the native replays nor the local [Lean bounds](../intents/I0444-activation-control.md) establish full protocol security.

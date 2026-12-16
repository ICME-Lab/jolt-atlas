---
id: I0432
from: [I0001, I0127, I0149, I0218, I0221, I0225, I0266, I0327, I0406, O0072, O0075, O0111, O0128, O0134, O0149, O0154, O0157, O0160, E00390, E00392, E00394, E02977, E02979, E02996, E03009, E03011, E03012]
keywords: [Akita, proof time, quality constraint, noninferiority, useful throughput, generation, paired losses, eligible procedures]
---

# At a given inference quality, how fast can the Akita prover become?

Let m be a registered integer procedure, p one of its complete proving schedules, and r the original checkpoint with a declared inference policy. Fix a request population and a scoring rule per task. For each tolerated drop δ define the feasible set by Q(m)−Q(r)≥−δ. For multiple tasks, use the intersection of the corresponding constraints. A high aggregate score can conceal failures in retrieval or long generation. Use the [reference policy](I0406-bf16-quality.md), compare answer validity and stopping, and keep precision, inference procedure and exact verification as separately identified properties.

## Time at a fixed workload

For every feasible procedure and sound schedule, measure the time to produce an independently verifiable proof on matched hardware at the same batch and context. Report mean, spread, peak memory and proof size, and identify the end of precomputation. Include the time for a warm worker to execute the specified arithmetic, generate the witness, commit and open. Also separate the incremental proof cost when the unproved forward is available. Where registration differs by model and stays reusable, show both the online measure and

    seconds per request = online seconds / requests + registration seconds / lifetime requests.

Do not compare a powered-on full inference run to a reduction supplied with unpriced inputs. Match the accepted outputs, prefill and generation semantics, security assumptions and verifier resources. The complete [Q10](../observations/O0075-paired-memory.md) and [Maverick](../observations/O0111-causal-maverick.md) records use different machines, models and protocols. They identify expensive parts within their own settings. No cross-model ratio follows. A new verifier claim that proves only a stage remains a stage result.

## Time per correct answer

A decoding procedure can change its own workload. For n comparable requests, let C be total scored successes, t total warm prover time and R the allocated registration cost. The second objective is (t+R)/C. Include time from errors, caps, rejected completions and retries under the policy. C=0 gives no useful throughput. If only a workload counter X has been measured, compare X/C and give its unit. A schedule with count X₁ and C₁ successes beats the corresponding stage of a baseline with X₀ and C₀ only when the ratio of average costs per counted unit is below

    (X₀ C₁)/(X₁ C₀).

This test is different for positions, live pairs, padded leaves and arithmetic work. If time is a sum of terms, compare the total. For a fixed complete profile with time T and a separately removable disjoint part A, replacing that part by one costing A/r and adding work H gives T′=T−A+A/r+H under unchanged other costs. The limiting speedup at H=0 is T/(T−A). A byte reduction alone supplies neither r nor A. Nested or asynchronous timings cannot be freely added.

## Evidence for eligibility

Use illustrative tolerances of 1, 3 and 5 percentage points when no user tolerance is fixed. For each task show observed eligibility and lower-endpoint eligibility separately. For a paired 95% interval [L,U], report supported at a tolerance if L≥−δ, below if U<−δ, and unresolved otherwise. Use the common reference stream for the main contrast. A second independent reference stream gives a noise diagnostic. Resample problems with every associated run together and keep alternative judges separate. In a broad search treat this as a screen and use an independent sample for confirmatory claims. Intervals do not eliminate deployment, engine or test-selection uncertainty.

Use the evidence at the applicable scope. A next-token proxy can eliminate a poor candidate from development. Keeping its place on that screen does not certify task-level eligibility. Report empty sets when no variant qualifies. Rank the fastest supported procedures only within a comparable population and measurement level.

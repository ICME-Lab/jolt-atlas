---
id: I0432
from: [I0001, I0127, I0149, I0218, I0221, I0225, I0266, I0327, I0406, O0072, O0075, O0111, O0128, O0134, O0149, O0154, O0157, O0160, E00390, E00392, E00394, E02977, E02979, E02996, E03009, E03011, E03012]
keywords: [Akita, proof time, quality constraint, noninferiority, fixed prompt and response, generation, paired losses, eligible procedures]
---

# At a given inference quality, how fast can the Akita prover become?

Let m be a registered integer procedure, p one of its complete proving schedules, and r the original checkpoint with a declared inference policy. Fix a request population and a scoring rule per task. For each tolerated drop δ define the feasible set by Q(m)−Q(r)≥−δ. For multiple tasks, use the intersection of the corresponding constraints. A high aggregate score can conceal failures in retrieval or long generation. Use the [reference policy](I0406-bf16-quality.md), compare answer validity and stopping, and keep precision, inference procedure and exact verification as separately identified properties.

Optimize over complete integer procedures. Examples include a different representation of the recurrent state, a calibrated replacement for an expensive nonlinearity and a rescaling delayed until after a [whole feed-forward projection](I0443-virtual-swiglu.md). Evaluate the resulting task behavior even if a new operator has no single equivalent bit width. When the procedure changes, compare the strongest feasible proof of each one. Include a second comparison at identical arithmetic to account for the proof technique itself.

A useful comparison might use 10 and 20 fractional bits in the same operation. Vary the precision even when this changes some decisions. At every tolerance, include the lower precision if the loss is acceptable and choose the fastest eligible proof. Accuracy loss and proof time can both be nonmonotone in the width. Specify the operands, integer ranges, rounding, table sizes and precision elsewhere. Pair a change to the rounding rule with an ordinary rounding control at the same scales. Retain matched-precision comparisons to isolate improvements in the proof itself.

## Time at a fixed workload

For every feasible procedure and sound schedule, measure the time to produce an independently verifiable proof on matched hardware at the same batch and context. Report mean, spread, peak memory and proof size, and identify the end of precomputation. Include the time for a warm worker to execute the specified arithmetic, generate the witness, commit and open. Also separate the incremental proof cost when the unproved forward is available. Where registration differs by model and stays reusable, show both the online measure and

    seconds per request = online seconds / requests + registration seconds / lifetime requests.

Do not compare a powered-on full inference run to a reduction supplied with unpriced inputs. Match the accepted outputs, prefill and generation semantics, security assumptions and verifier resources. The complete [Q10](../observations/O0075-paired-memory.md) and [Maverick](../observations/O0111-causal-maverick.md) records use different machines, models and protocols. They identify expensive parts within their own settings. No cross-model ratio follows. A new verifier claim that proves only a stage remains a stage result.

## Matched requests

Fix each complete prompt and response before any timing comparison. Include all pairs even when the reference response has a poor task score. Reuse the same token IDs, boundary, positions, output rule, model revision and declared randomness. If a model cannot prove a given claim, report the case and the reason. A failed or incomplete proof cannot obtain credit for a faster time. Accuracy is a constraint on the candidate procedure. The matched proof cost is per request. [E03098](../events.md) supersedes the earlier use of free-generation work per correct answer as an efficiency objective.

For a fixed complete profile with time T and a separately removable disjoint part A, replacing that part by one costing A/r and adding work H gives T′=T−A+A/r+H under unchanged other costs. The limiting speedup at H=0 is T/(T−A). A byte reduction alone supplies neither r nor A. Nested or asynchronous timings cannot be freely added.

## Evidence for eligibility

Use illustrative tolerances of 1, 3 and 5 percentage points when no user tolerance is fixed. For each task show observed eligibility and lower-endpoint eligibility separately. For a paired 95% interval [L,U], report supported at a tolerance if L≥−δ, below if U<−δ, and unresolved otherwise. Use the common reference stream for the main contrast. A second independent reference stream gives a noise diagnostic. Resample problems with every associated run together and keep alternative judges separate. In a broad search treat this as a screen and use an independent sample for confirmatory claims. Intervals do not eliminate deployment, engine or test-selection uncertainty.

Use the evidence at the applicable scope. A next-token proxy can eliminate a poor candidate from development. Keeping its place on that screen does not certify task-level eligibility. Report empty sets when no variant qualifies. Rank the fastest supported procedures only within a comparable population and measurement level.

## Current candidates

The [held-out comparison](../observations/O0213-quality-confirm.md) screens full r20 at three and five percentage points and compact Q10 at five under the conservative joint rule. Keep both as controls on the same fixed responses. Passing the screen licenses no claim about a different FFN, norm or sampling policy. A cheaper proof that preserves the exact numerical rule inherits this evidence. A new rule needs its own quality comparison. The original g26 offers a useful matched attention control, with weaker evidence on this panel.

On the [reused generation panel](../observations/O0238-shared-slopes.md) the r20 rank switch also cleared the illustrative three- and five-point sensitivities against BF16. The one-point question remains unresolved. Use the same prefill and response for the proof comparison and re-evaluate larger joint changes independently.

Use [the exact prefix at p=16](../observations/O0243-prefix-history.md) as a fixed-history control. Its mean target loss is 0.000560 above BF16 on the reused 64 histories. The full g=18 virtual FFN at v=20,f=10 remains of interest. Compare their task-level scores and proof costs before applying any quality tolerance.

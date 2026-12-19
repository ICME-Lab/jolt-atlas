---
id: I0813
from: [I0001, I0802, I0807, I0808, I0809, I0810, I0811, I0812, F6388, F6585, F6594, F6605, F6691, F6692, F6726, F6727, F6730, F6731]
keywords: [soundness, Qwen3 4B, full report, strict decision, extractor outputs, Akita, binding relation, time-success ratio]
---

# From an accepted report to a work bound

Can a single implication start at a false public report of the registered integer machine and reach the probability bound of I0812? Use the original extraction error and the probability of a successful comparison on the extractor's actual outputs. Keep the handling of a differing final model inside that comparison. Avoid assuming a probability bound on the false-report event itself, or a joint-independence assumption on the two transcripts or even on two extractor runs.

Work with the mathematical transcripts in [I0808](I0808-cuts.md) and [I0810](I0810-affine.md), the schedule of [I0809](I0809-projected-work.md) and [I0811](I0811-profile.md) and the setup law of [I0812](I0812-admission.md). The protocol does not include a software refinement claim.

## Statement

Fix the integer network, public policy and validated request before the run. Recompute registration under the sampled setup. Use a classical oracle prover with a single final submission. In the following table use the comparison probability on the uniform-setup experiment, measured before the setup transfer. Include Lemma 10.20's truncation term if using strict time. For the original equations also include $U$ defined below. Call that sum $A$. In the paired experiment take its arithmetic mean over projections. Count $Q$ original prover calls over both domains combined, including any calls on abandoned prefixes.

| Projections | $d$ | Lower bound on statistical slope bits | $k$ for 100 bits | $k$ for 120 bits | $k$ for 121 bits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single | 232 | 120.142 | 268435223 | 23 | |
| Common report pair | 116 | 121.142 | 268435339 | 139 | 11 |

For $q=(2^{64}-59)^2$ and each $Q\ge 1$ the conditional conclusion is

$$
  \Pr[F]\le \min\big\{1,\, dQ/q + (1+2^{-40}) A + 2^{-702}\big\}.
$$

Each column headed by a $k$ gives the sufficient condition $qA\le kQ$ for $\Pr[F]\le Q/2^b$ at that budget. The time-success claim at level $b$ requires these bounds throughout the relevant budget range. No such estimate of the original comparison terms is part of the statement. $Q$ is an oracle count, and a concrete time or gate claim also needs a cost model for the original computation. See [I0607](I0607-work-factor.md) and [I0809](I0809-projected-work.md) for the distinction.

The event $F$ may be any of the following in [F6746–F6751](../Akita/Q4SoundReport.lean).

* A verifier accepts a report unequal to [the entire expected record](../Akita/Q4Report.lean) on the submitted response. This includes errors in predictions even after a prior mismatch, the match count, first difference, boundary and generation decision.
* It accepts with a true generation flag for a false prompt-only claim.
* It accepts with either Boolean error concerning that claim.

Both verifiers must accept the same report in the pair. The result concerns the mathematical inference function. It makes no assertion about how close that function is to floating-point inference.

## Proof and separation of assumptions

1. [F6732–F6734](../Akita/Q4Evidence.lean) supply the two application segments of [Akita, Definition 10.16](https://opencryptology.org/2026/1983/text) from the replay rules of F6691 or F6692. The conditions include the initial and terminal defects, price, persistence, availability of comparison witnesses and initial extraction map. Use the concrete maps of F6579. Use the proof of I0808 for source comparison with registration, and of I0809 and I0811 for the chosen suffix. In particular this use of Theorem 10.17 goes through its general checkpoint statement. Theorem 10.45 alone would leave differences in commitment time, registration and schedule unresolved.
2. Modify the prover once by admission and short-history replacement. Apply Theorem 10.17. Apply Lemma 10.20 to the algorithm running this same extractor on the same initial transcript and returning the output of [F6735](../Akita/Q4Output.lean) on accepted transcripts. Keep any emitted binding witness. On an initial witness with different decoded model use the specified registration comparison. On all other outcomes return nothing. This processing is deterministic and uses no oracle rerun. The algorithm does not test whether the network's report was false. The relation used in the proof distinguishes a miss from an initial or binding witness. Any purported outputs can also be checked against the two relations. Include all work, even checking and registration, in the cost. The number of expected prover invocations remains at most $(Q+2)8626396803268608$ for each projection.
3. Restrict this extractor distribution to an admitted outer tape $x$, integrating over its remaining coins. Its probabilities give the function in [Law](../Akita/Q4Output.lean). This needs only the elementary inequalities for probability of events. A finite upper bound on the extractor's support or a worst-case rerun bound is unnecessary. Never condition the theorem on a rare choice of registration or output. Instead use only the two estimates on the sum over all original trials. The external interface [Paper](../Akita/Q4Reduced.lean) consists of nonnegativity and these estimates under the two segment conditions. Writing $W$ for the sum of the visited upper prices of I0809 on this experiment, $A_0$ for the comparison bound and $b$ for the modified verifier's decision, they are
   $$
     q\Pr[b=1\land\mathrm{miss}]\le\mathbb E[W],\qquad
     \Pr[b=1\land\mathrm{comparison\ returned}]\le A_0.
   $$
   They are in unnormalized field units in Lean. Their left sides use no report correctness condition. The cited original results are inputs, with the mathematical application and schedule arguments in the linked notes. The Lean proof does not reprove those original results or formally derive the resource estimates for an arbitrary algorithm.
4. For the original equations let $U$ be the uniform-trial probability of $b=1$ and a returned initial witness with matching registered model, unstable trace and false report. The precise trace condition is failure of [F5878](../Akita/Q4Early.lean). This is a residual event in the chosen extraction proof. No small upper bound is inferred from the Akita paper. For the revised equations [F6737](../Akita/Q4Output.lean) and F6743 give $U=0$ on every tape by the initial relation. Its content depends on the changed rule of F6692 and cannot be transferred to the original equations by a tag change.
5. [F6739–F6741](../Akita/Q4Experiment.lean) allow each projection its own independent guard-bit table within the common outer law, with arbitrary adaptive reads. The verified short bound holds directly in the real experiment. A real run retained in the false-report event maps to a modified accepted run on the uniform experiment. On each such run the probability of a miss, a returned comparison or the event in step 4 has sum at least one by F6735 and F6736. On other tapes all three are nonnegative. Extend by zero on rejected trials. Summing gives F6744 and F6745, the retained estimate of I0812 for $A=A_0+U$.
6. Apply the setup transfer and the corresponding single or joint cost estimate. On the pair use the same set of false joint tapes in both projections, whose visits have pathwise sum at most $Q$. The proof never forms a product of the acceptance probabilities. The whole-unit conditions and the setup factor are those proved in I0812.

## Scope

For the revised equations the only numerical parameter on full keys other than the explicit statistical terms is the original computational comparison bound at the stated reduction cost. The setup and challenge laws, formation of chronological questions and answer blocks, identification of the three certified sources and observation of guard bits are hypotheses describing the mathematical experiment. A transcript using another key or answer law requires its own argument. The formal results make no statement about an executable, actual hash function or unverified security label.

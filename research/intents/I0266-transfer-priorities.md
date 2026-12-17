---
id: I0266
from: [I0001, I0002, I0003, I0008, I0009, I0013, I0018, I0020, I0028, I0029, I0031, I0035, I0038, I0052, I0112, I0171, I0225, I0230, I0234, I0264, I0265, O0045, O0072, O0098, O0109, E02171, E02173]
keywords: [Akita, integer inference, model families, quantization, proof cost, lower bounds, witness elimination, independent verification]
---

# Which mathematical constructions remove work across model families?

The purpose of [I0001](I0001-goal.md) is the efficiency frontier for Akita inference proofs. Maverick supplies a matched FlashProve workload. Qwen3-0.6B supplies a different integer specification and a smaller setting for exact checks. Study [Qwen3.5-9B and Qwen4-35B-A3B](I0392-qwen-targets.md) without assuming their activation, head, expert or quantization rules from the model name. Keep agreement with the specified integer function and independent acceptance of each request. Do not infer a bound for a larger network from one smaller execution.

The [first connected chain](I0559-connected-claim.md) records the shared causal invariant, the attention, FFN and output contracts, and where a different architecture must change the proof. The Qwen3 numbers are specific to its arithmetic and workload.

Start new arithmetic designs from the [original checkpoint and matched evaluation](I0406-bf16-quality.md). Investigate which rounding rules and weight alphabets fit the actual Akita reductions at useful quality. Include failed and unfinished generations when comparing workloads.

## What the benchmark changed

In the [normalization profile](../../bench/akita-opening-chain/results/norm-sums/all/verify.log) the trace image transformations took 4.282 s across 48 layers. The three occurrence intervals were 40.922, 31.883 and 28.000 s. Local equation preparation and reduction were 40.322 and 26.961 s. All online operations took 408.048 s. These intervals include orchestration and device work. Some other phases overlap. Even eliminating these particular image transformations for free would recover only 1.05% of that measured time if everything else stood still. This says little about changing the number of committed coefficients, the verifier, memory traffic or an alternative device schedule.

The [Q10 result](../observations/O0072-direct-bins.md) already has one opening over six groups. The [Maverick result](../observations/O0109-norm-sums.md) retires a trace at each layer, uses one shared model opening and gives a different balance of memory and work. One combined proof cannot be assumed cheaper when a fresh challenge needs all original data again. The [paired attention control](I0264-causal-maverick.md) separates a transfer of mathematics from performance of one implementation.

## Compare constructions on a common set of quantities

For each family use the actual diagram of integer operations, with explicit fanout, denominator limits, cardinalities of quantized outputs and dependence on position, channel, expert and request. Allow a different layout or proof system for each subproblem with Akita as the PCS throughout.

- How many distinct bounded source integers or polynomials survive the algebraic reductions? Which may be virtual? Count separately values per model, batch, request, layer, row and pair. Include all auxiliary bits, exceptions and pre-challenge commitments.
- Which operations scale with the number of positions, which with its square, and which with all weights including unused experts? Which disappear mathematically? Count live lookups, padded leaves, number of product arguments, per-round degree, independent evaluations, fold responses and bytes surviving challenge boundaries.
- Which common point, shared axis, short signed digit or negacyclic shift enables the saving? Name the cost of proving reconstruction and all new links. A bound used only to select an exact arithmetic kernel does not require the verifier to trust a distribution. An adaptive encoding must be authenticated.
- What information must a recipient know, learn and process? Preserve the original statement, distinguish per-instance from amortized work, and keep field lifting, reduction error, commitment security, honest completeness and Fiat–Shamir conversion separate.

## Priority after the transfer

1. Seek relations that remove a repeated test or entire witness across integer procedures. Start with a [shared denominator](I0267-shared-divisor.md), then address large families of quantized nonlinear maps and the impact of padding. Give both a construction and an obstruction for plausible cheaper alternatives.
2. Reconsider where the application and Akita can share a linear reduction or a commitment across layers. Price the surviving challenge-dependent information using [I0039](I0039-after-response.md) and the fixed model and per-request distinction of [I0225](I0225-priorities.md). The important case is a change in the number of passes, independent of kernel speed.
3. Use [the observed low-bit distributions](I0265-low-bit-operators.md) to choose between provably exact representations or fast paths. Separate model-independent bounds, a one-time certificate for a fixed model and a measured exception rate. Match the workload only after the improvement survives this accounting.

This order is provisional. A candidate whose only gain is an unoccupied part of a padded table needs a second use for that capacity or a different proof schedule before committing to a new end-to-end implementation.

## Revisit after the fixed-workload clarification

Hold the complete prompt and response fixed as in [I0001](I0001-goal.md). A tolerated loss of predictive quality changes the set of usable arithmetic relations. Screen broad changes before filling in a narrow precision sweep.

| Change | Potentially removed work | New costs or risks | Priority evidence |
|---|---|---|---|
| [Virtual SwiGLU](I0443-virtual-swiglu.md) | Every early hidden plane and intermediate rescale in the FFN | Raw gate alphabet, weighted late data, one projected product of registered weights, integer envelopes | The [static certificate](../observations/O0169-virtual-mlp.md) passes in all 28 layers. [All 28 FFNs](../observations/O0173-swiglu-proof.md) cost 16% less author time and 30% more verifier time at fixed arithmetic. Prioritize the remaining occurrences, model linkage and independent quality. |
| [Rank-one innovations](I0417-delta-innovation.md) and [blocked reads](I0398-delta-band.md) | Position-by-position matrix state in the recurrent majority of both [future models](I0392-qwen-targets.md) | Drift and decay quantization, new vector features, proof of forgetting and boundaries | Prioritize the cost and stability of the compressed recurrence alongside the FFN. |
| Kernel or selective attention | Quadratic occurrences in the remaining global attention heads | Adaptation, missed keys and retrieval accuracy | The [fixed mask](../observations/O0163-sink-quality.md) changed high-margin predictions. [Public token groups](../observations/O0172-remote-buckets.md) did not clearly beat an equally wide recency control. [LoLCATs](https://arxiv.org/abs/2410.10254) motivates training a replacement. Evaluate the cost of obtaining comparable quality. |
| [Shared rounding cells](I0442-coupled-rounding.md) | A fraction of the remainder words and product leaves | New rounding errors and catalog thresholds | A useful primitive wherever a final rounding survives. The [previous attention profile](../observations/O0167-common-proof.md) spends most time outside these words. |

The first candidate can affect every layer of the small dense control and both larger targets. In a routed model, multiply by the routing weights before contraction and account separately for routing and expert selection. The second targets many recurrent layers but depends on a different state geometry. A result about the public stage of one layer alone does not rank complete inference proofs.

[I0456](I0456-routed-ffn.md) replaces the three different virtual FFN model queries by one common point with three sources and explicit coefficient masks. The [support counts](../observations/O0176-routed-ffn.md) favor a common projection over a complicated sparse union for long, wide batches on the comparator. The single-request cost still includes a full second projection. Price this first and look for a way to avoid it using the early contraction. The old independently accessible expert design remains relevant at small support.

[Independent affine replacement](../observations/O0179-affine-channels.md) is on hold. Even the smallest tested mask changed substantially more strong predictions than v16, and the apparent calibration advantage reversed. The [signed output interval](../observations/O0178-signed-gate.md) opens another option for restoring activation tails without a per-neuron range proof. Preserve the zero-change work on occurrence costs as a control.

The Q10 limb work transfers to [the updated virtual FFN reader](../observations/O0180-split-contraction.md). A 64-bit accumulation bound on centered halves avoids the earlier per-column int32 constraint and removes most terminal time. Keep the dependency on signed short entries and bounded dot length explicit when extending this to the larger models.

[Variable denominators](I0460-row-divisibility.md) are tractable when short numerators exist independently of the quotient. The old residual layout already uses sparse high corrections. Exchanging one low word for another is unlikely to pay for an extra projection by itself. The possibility of carrying a single row across both normalization and skip changes the comparison. Check the resulting quality and the size of the fused rounding interval.

The [full review](I0464-program-review.md) reopens the paired occurrence descent, the two recurrent reads and linear normalization on the unrounded residual. The [counts](../observations/O0184-program-review.md) place the Qwen3 attention to FFN crossover at 383 positions and the 9B crossover at 6143 by scalar site count. Prioritize reductions that preserve virtual keys and apply before expansion. Hold extra divisibility checks and another curved quantizer until they save an entire source or improve the observed error trade.

The [joint trajectory comparison](../observations/O0248-level-history.md) favors testing a short one-refinement FFN with rounded V and a wider shared scale with virtual V/O. Keep the reference, inference and proof layers of the comparison separate. In parallel revisit the [rational comparison](I0540-cubic-probe.md). Its degree and subfield arithmetic may transfer even where this choice of quantization fails.

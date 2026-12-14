---
id: I0121
from: [I0001, I0077, I0103, I0104, I0111, I0112, I0114, I0115, I0120]
keywords: [Akita opening radix, signed digit decomposition, range product tree, SIS norm bound, registration]
---

# What changes if we vary only Akita’s internal decomposition while keeping 3-bit LLM digits?

The [standard fp64 configuration](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-config/src/proof_optimized.rs) permits opening digit widths of 3–6 bits. The upper limit of 3 in the [previous search](I0111-columns.md) was an experimental setting. It can vary independently of this input contract of signed 12-bit weights and signed 3-bit request digits.

The [official range check](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/sumcheck-stages.md) imposes a tradeoff. For digits allowing 2ᵇ values, reflection symmetry of x(x+1) reduces the number of roots to 2ᵇ⁻¹. There are 4 roots at b=3 and 8,16,32 at b=4,5,6. Splitting into products of at most 4 roots gives 1,2,4,8 groups. When shortening a long encoding, how much do the range product tree and extra Folds grow?

[Quotient-free evaluation](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/ring-relation-checking.md#costs-and-current-schedule-choices) is also known. Plans in the pinned version retain quotients alongside coefficient packing at the root and the following stage. We make no assumption of mathematical necessity for this restriction. Using plans accepted by official checks, we examine how far the same weight registration can be retained. We consider digit count, the witness following the root, subsequent stages, proof size and reuse of existing GPU arrays separately.

## What must be registered again to change width?

[Lean F0441–F0449](../Akita/OpeningBasis.lean) count required digits for all base-field elements and logical groups of range checks. Signed base-16 notation with 16 digits has a shorter positive range, but allowing representatives obtained by subtracting the prime once covers the full domain. Full-width 64-bit elements require 22,16,13,11 digits at b=3,4,5,6. Evaluating each digit’s groups of 4 roots separately gives 22,32,52,88 groups in total. These counts do not predict runtime under independent evaluation of all range equations.

The [official A and B check](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-planner/src/planner.rs#L161-L192) compares both coefficient bounds with registration declarations. Each B coefficient includes a difference of two opening digits. The diameter of 2ᵇ consecutive centered integers is exactly 2ᵇ−1. We compared [F0450 and F0451](../Akita/WideResponse.lean) with the [published bound calculation](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-params/src/sis/norm_bound.rs#L24-L44). In both actual weight and digit registrations B has ring degree 128 and bound 7. The [declared and required values](../../bench/akita-opening-chain/results/qwen3-fold/producers.csv) give required bounds of 7,15,31,63. Keeping this declaration and check therefore precludes b>3 at the root. Substituting measured maxima for weights or request digits cannot remove the condition.

## Changes possible with existing registration

The [8 successful variants](../../bench/akita-opening-chain/results/qwen3-fold/widths.csv) and [6 rejected fixed-width variants](../../bench/akita-opening-chain/results/qwen3-fold/widths.log) each use 24 variables, 36 weight tables and 6 tables per request. We submitted all to the original checks. The table counts coefficients output by each nonterminal Fold. Subsequent columns sum the 6 Folds after the root.

|Widths searched|Actual width sequence|Standalone root|Standalone subsequent|Joint root|Joint subsequent|
|---|---|---:|---:|---:|---:|
|3 or 3–4|3,3,3,3,3,3,3|39,268,352|6,742,912|45,457,408|6,766,208|
|3–5|3,3,3,3,3,3,5|39,268,352|6,540,800|45,457,408|6,564,096|
|3–6|3,3,3,3,5,6,6|39,268,352|6,343,680|45,457,408|6,366,976|

Searching 3–4 produced even the same plan file. Searches over 3–5 and 3–6 can reuse the weight commitment, but the model fingerprint including the catalog changes. At the standalone root, outer responses for the 36 weight tables alone account for 12,976,128 coefficients. Tuning only subsequent stages under the same registration cannot eliminate this cost.

## New registration

In [6 replanned variants](../../bench/akita-opening-chain/results/qwen3-fold/rebuilt.csv) we matched registration and opening widths. W retains inner ring degree 2048 while the outer degree becomes 256. At b=4,5,6 standalone roots have 28,112,896, 24,037,376 and 19,066,880 coefficients. Joint roots for 2 requests have 33,724,416, 28,905,472 and 22,814,720. The number of subsequent stages changes too.

In the CSV, z, e and t count decomposed folded responses, openings and outer responses respectively. overhead counts the remainder. shapes suppresses consecutive repetitions of identical shapes and lists table count, inner ring degree, position count, block count, physical opening width and digit counts for input, Fold, opening and outer response in that order. Costs include both groups even when the final two have identical shapes. proof_est is the planner estimate. We examine [actual proving and verification](I0122-new-registration.md) separately.

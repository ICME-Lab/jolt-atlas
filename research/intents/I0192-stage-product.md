---
id: I0192
from: [I0001, I0147, I0152, I0156, I0160, I0164, I0167, I0169, I0170, I0178, I0179, I0186, I0190, I0191, F0758, F0803, F0836, F0884, F1017, F1020, F1023, F1033, F1137, F1139, F1140, O0020, O0028, O0034, O0041, O0048]
keywords: [residual stages, range proof, grand product, zero padding, dummy power, short integers, recomputation, live memory]
---

# Can the 57 residual stages share one ordinary product proof?

[The 1,001-prediction proof](../../bench/akita-opening-chain/results/wideall/compare.csv) sends 73,968 bytes for the residual checks. The five products alone use 50,352 bytes. [O0041](../observations/O0041-tree-peak.md) and [O0048](../observations/O0048-opening-peaks.md) show why fitting one input vector in memory is an insufficient test for combining these proofs.

[FlashProve §11.1](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md#L733-L746) already combines lookup calls in a single product. [Celer §3](https://opencryptology.org/2026/1453/text) studies grand products including committed intermediates. [Blendy](https://opencryptology.org/2024/524/versions/20260428T172000Z.pdf) studies partial folding in multilinear sumcheck. [Scribe](https://www.usenix.org/conference/usenixsecurity26/presentation/baweja) uses external streaming. Here the key question is whether one can preserve the existing short inputs, count commitments, scalar messages and terminal reductions while combining an irregular number of stages within a bounded live set.

## Exact cancellation and a single read

There are 57 genuine stages of length 2^(b+2), each with four virtual words per coordinate. Add seven all-zero stages of the same length before subtracting the range shift z. Require a nonzero shift as in the existing [multiplicity check](I0167-multiplicities.md). If m is the padded length minus the real length, remove the public factor z^m from the root. Preserve the bit checks, count vector, and total for the 57 stages. Multiplying the number of dummy zeros into the claimed count total at b = 20 would reach the strict bound 2²⁸. A padded comparison after exact cancellation retains the degree of the real comparison in [I0179](I0179-comparison-risk.md).

At the terminal subtract one shifted read from z. Give the original 57 stages their own weights at the common six high coordinates and zero contribution from the rest. Use one existing range mixer for this equation. Preserve the per-stage scale, high correction and identity tests and all independent coins that they require. Check a changed dummy word even if the prover updates the product proof consistently. Charging the real count total alone would be unsafe without zero authentication.

## Live set

At b = 20 the padded tree has 2²⁸ leaves. First store products of eight neighboring words and their parents. Drop upper levels as they are proved. Restore products of four from the same short words just before their descent, after the older levels have been consumed. Then use [the earlier pair checkpoint](I0178-checkpoint.md) and [the two-round leaf grid](I0164-product-leaves.md). The stored upper levels and restored vectors each fit 2²⁶ extension elements at different times. Include the 512 MiB of raw padded words and the extra scan when comparing wall time and physical peaks. Measure the alternative where only the four-word level is retained as an additional level. Compare transcripts byte for byte.

For b = 16, 18, 20 the predicted arithmetic differences are 26,384, 31,824, 37,776 bytes. Test all shapes with independent verification and compare the exact Akita opening and total packet separately. Check how the reduction changes the number of high reads and what the verifier actually saves.

[F1196–F1207](../Akita/StageProduct.lean) prove the product cancellation, shifted terminal and level counts. F1200 constructs an adaptive false padding word. F1203 applies only to a discrepancy fixed before the evaluation challenges. See the [axiom audit](../../bench/akita-opening-chain/results/stage-product/axioms.log).

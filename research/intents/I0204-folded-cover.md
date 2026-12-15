---
id: I0204
from: [I0001, I0085, I0099, I0127, I0131, I0133, I0134, I0155, I0177, I0191, I0193, I0202, F0502, F0550, F0557, F0563, F0564, F0565, F0740, F0742, F0744, O0058]
keywords: [representative cover, greedy decoding, tied embeddings, Gram matrix, vocabulary projection, sumcheck, Akita, linear forms, sparse exception, Q10]
---

# Can the same Akita opening check a representative cover without sending either dense matrix?

[O0058](../observations/O0058-cover-bytes.md) isolates two linear-in-context disclosures. Reuse the [representative assignment](I0133-certified-head.md), [embedding link](I0155-embedding-link.md), and the [ordinary margin machinery](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-4-output-head.md#L267-L282), with the exact Q10 rounding and smallest-ID tie rule. [FEXIPRO](https://edisonchan-szu.github.io/publication/FEXIPRO.pdf#page=3) is precedent for exact norm pruning. The new question is whether to verify both its geometric input and all exceptions at existing terminal points.

## Small integer claims

Use one owner per predicted position, referencing an actual root. Keep the signed raw winner used by the ordinary path. Send just the diagonal and cross products needed by the nontrivial edges of the cover. Check these as field values with canonical signed bounds before evaluating F0563 in wide integer arithmetic. A squared distance with parameters p and h can exceed the prime. Its three constituent products are each bounded in absolute value by 2⁵⁶ at dimension 1,024 with signed 24-bit coordinates. Treat this bound on the authenticated final output and the registered norm buckets as hypotheses. Do not infer either one from aggregate shortness.

For a representative use a full vocabulary gap panel. On known rows enforce the ordinary gap against the rounded winner. On all other rows enforce the tighter owner bound. For each remaining position add a single tile covering the sorted distinct token rows already authenticated by the input link. Preserve the winner's own exact gap check in both layouts. Pad missing columns by the zero signed representation. Keep this conditional on digit and table capacity and on every winning ID being known. An unrepresentable request still has the full vocabulary path.

## One bilinear sum

Write H for the first residual, X for the last normalized table, and π for the owner map. The short tile uses H at the first occurrences of known IDs. Let Hₐ be their linear combination with the original channel weights a. For the nonrepresentative mask v on the original time weights b, send one claim f = Σᵢ vᵢ ⟨Xᵢ,Hₐ⟩. Use f in the model reduction for that tile. Once f is fixed, draw independent diagonal and cross coefficients s and t and prove

    f + Σᵢ (sᵢ Aᵢ + tᵢ Cᵢ)
      = Σᵢ,ₖ Xᵢₖ (sᵢ Xᵢₖ + tᵢ Xπ(i),ₖ + vᵢ Hₐ,ₖ).

Unneeded coefficients are zero. This quadratic sumcheck needs two final scalars. Push the owner and occurrence maps onto the row coefficients. The two scalars become two linear forms on H and X with the same channel point. After both are fixed, batch them into the residual sumcheck with fresh coefficients. Reuse its original two terminal evaluations and full high-word corrections. Keep all commitments and the final Akita opening unchanged in shape. A prover sending the geometric scalars after seeing the mixing coefficients could cancel errors. Check the order in code.

Compare against both existing complete paths with the same response. Separate public bytes, model-dependent bytes, real proof and verify times, GPU-relevant arithmetic, digit checks, memory and additional local soundness obligations. Test deliberately false Gram and winner statements as well as malformed packets.

## Result and boundaries

[F1353–F1367](../Akita/FoldedCover.lean) give the lift, transfer, panel capacity, transpose and the field identities for the two forms. The Gram bound applies to each inner product. The Cauchy comparison uses wider integers. The last example shows why sending f after mixing would let an error cancel. In [the compact path](../../bench/akita-opening-chain/research/qwen-fold/cover_claims.inc), site 18010 fixes f before 738 coefficients, 18011 sends 20 pairs of quadratic coefficients and 18012 binds two endpoints. Site 18013 then injects the two linear claims. Together with the ordinary embedding link this adds 45 extension elements, or 720 bytes, against the former cover. Sending 430 norms and 308 cross products uses 5,904 bytes. Owners and raw winners use 6,006 more.

[O0059](../observations/O0059-compact-cover.md) compares those sizes with both existing encodings. [The reader](../../bench/akita-opening-chain/research/qwen-fold/cover_read.inc) relies on a trusted registration and the separately authenticated limits on the final row. Entrywise rounding still has to satisfy the model trace relation. Use the ordinary variant for an unsupported assignment. These local equations and negative examples leave the extraction and composition problem open.

---
id: I0180
from: [I0001, I0020, I0049, I0145, I0149, I0150, I0156, I0167, I0169, I0172, I0175, I0178, I0179, F0171, F0231, F0534, F0660, F0666, F0667, F0690, F0696, F0704, F0705, F0784, F0949, F0953, F0954, F0955, F0976, F1035]
keywords: [virtual rounding, Logup*, paired slacks, weighted multiplicity, missing key, causal attention, polynomial identity, padding, Akita]
---

# Can the two rounding inequalities themselves detect a missing quotient?

[I0172](I0172-late-residues.md) sends no public quotient counts but still creates an array of 65,536 counters. Every folded causal occurrence increments a counter during inference. Two signed planes are needed in the auxiliary Akita commitment. Can we remove the counter pass and both planes without assuming nonzero weights, even with many repeated invalid keys?

[Logup*](https://opencryptology.org/2025/946) aggregates weighted lookups by index. [LogUp-GKR](https://opencryptology.org/2023/1284) reduces rational sums, and [FlashProve §11.3](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-3-attention-segment.md#L304-L349) gives both integer inequalities for the rounded output. The relevant extra structure in [F0704](../Akita/Winner.lean) is that the two projections of the inequalities have opposite coefficients on the unknown value difference. [Akita's extraction discussion](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/specs/transcript-grinding.md#L293-L311) rules out simply treating the signed source format as a range proof on an extracted table.

## The polynomial before any late commitment

For every live occurrence i of the folded rectangle the numerator is

    wᵢ = αᵢ + βᵢ + 2(αᵢ − βᵢ) Δᵢ.

Here Δ is the projection of V minus the claimed output on seven channel coordinates. The lower and upper coefficients each consist of the tree mixer and n address factors. These factors address the row, head, inequality, call and block. For a depth-D tree n = D−7. The [scalar call layout](../../bench/akita-opening-chain/research/qwen-fold/packed.inc) keeps both slacks inside the same aligned call. [The reader](../../bench/akita-opening-chain/research/qwen-fold/qa_reads.rs) uses the same mixer for both.

If every coordinate and every mixer takes the value 1/2, αᵢ = βᵢ and wᵢ = 2⁻ⁿ. This assignment is a test of polynomial nonvanishing, never a choice of verifier coins. The actual challenges are fresh. Variable sharing between rows, heads and histograms is allowed. Choose just one offending key from the fixed live witness. For its entire nonempty fiber, multiply the sum of the test values by 2ᴹ where M bounds n. This gives a positive integer at most the number of occurrences times 2ᴹ. Check it is below the characteristic. The individual values may cancel at the actual coins, but a nonzero polynomial of degree at most D+1 vanishes only on a bounded fraction of the uniform tape.

## Preserve the exact padding convention

Padded rows have no slack projection. The original trace writes key zero there. Let P be the number of padded occurrences. After committing only Cᵤ = Σ wᵢ over live keys and the claimed exponential sum, draw μ and z. Test

    Σlive wᵢ/(z−Uᵢ) + μ Σpad 1/(z−Uᵢ) = Σᵤ Cᵤ/(z−u) + μ P/z.

Reject poles on either side. The zero padding term is public and external to the table tree. The omitted attained maxima retain their original correction. If any padded key is nonzero, its multiplicity is a nonzero coefficient of μ even in the presence of live keys at the same pole. For a live key outside the table, select its fiber before drawing the range coordinates. Only if it vanishes can the late C conceal it without paying the rational test's own conditional error. For valid live keys the unshifted weighted read still must be correct.

Avoid inferring validity from a host-side i16. Check a misplaced padded key, an out-of-domain live key that collides with other occurrences, the degenerate zero coefficient case and the all-live case. Account separately for the extra field units, any saved memory traffic, the size of L, the opening schedule and measured prover work. The right-hand commitment is small already. For long contexts it would be repeated if lookup poles have to be split into independent comparisons.

## Ideal experiment

[SlackWeights.lean](../Akita/SlackWeights.lean) gives the exact finite event in F1054 and combines it with the existing early comparisons in F1055. F1041 through F1048 permit different address widths and variable sharing. F1057 illustrates why reasoning about an arbitrary realized weight in isolation would fail. See the [axiom report](../../bench/akita-opening-chain/results/slack-weights/axioms.log).

The application requires the keys, selected addresses and value tables to be fixed before the last range rounds. The [packed layout](../../bench/akita-opening-chain/research/qwen-fold/packed.inc) places planes 144 through 175 together in the 64-plane call starting at plane 128. Both slacks of each row therefore use the same channel point. The [product reduction](../../bench/akita-opening-chain/research/qwen-fold/residual.rs) makes a fresh point at its last depth and the enclosing call samples a new mixer. At height 1,024 there are at most 27 coordinates including the seven channel bits. Under the algebraic hypotheses of the theorem, the live cancellation and rational tests together cost at most (28 + 234,946,560)/q. That remains below the early cap in [I0179](I0179-comparison-risk.md). This is a statement about genuine evaluations on ideal draws. It does not prove extraction, Fiat–Shamir security, the other reductions or the mapping from Rust memory to mathematical tables.

There are 234,881,024 stored occurrences at this height. Omitting a four-byte read and write per occurrence removes 1,879,048,192 logical bytes of counter updates on a small array. A cache hit still counts in this number. The two omitted signed 16-bit planes occupy 262,144 bytes, before any commitment overhead. The weighted accumulator, the fraction tree and the separate range histograms remain.

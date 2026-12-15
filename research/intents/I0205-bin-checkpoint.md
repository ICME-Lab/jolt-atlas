---
id: I0205
from: [I0001, I0048, I0107, I0130, I0172, I0179, I0180, I0195, I0196, I0201, I0202, I0204, F1040, F1045, F1046, F1053, F1054, F1191, F1333, F1343, O0057]
keywords: [Akita, checkpoint extraction, Fiat-Shamir, late commitment, paired slacks, live fiber, conditional soundness, multiaffine, attention lookup]
---

# Which tables must be fixed before drawing the two lookup challenges?

Use [Akita Definition 10.16 and Theorem 10.17](https://opencryptology.org/2026/1983/text#page-78) for the checkpoint structure and Remark 10.18 for the guard. Also compare the [Akita explanation of claim batching](https://layerzero-labs.github.io/akita/how/transcript.html#the-loss-of-a-claim-batching-challenge), [Attema, Fehr and Klooß](https://link.springer.com/article/10.1007/s00145-023-09478-y) and [FlashProve's proof map](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/lean/SOUNDNESS-PROOF-MAP.md#L375-L389). An extractor receiving a certificate at the end cannot assume free access to a binding commitment's contents at the start.

## The candidate changes once

The five early groups commit to the model, low digits, attention, high columns and residual tables. The last group authenticates the weighted histogram C. Its entries depend on the earlier slack coefficients. Holding C fixed from the start would exclude honest runs. Choose the first checkpoint immediately after all early commitments and hints enter the statement. At this checkpoint a collision map has to compare the five early sources only. Put a second checkpoint after the bytes for C and the exponential sum v, before the nonce and the two draws. Its candidate carries both the original sources and C. Compare the early sources before using the comparison for C. Treat two different weak encodings with the same application meaning consistently.

The fault at the boundary must be meaningful to both sides of the cut. Use a padded key different from zero, a live key outside the domain, or v different from the true weighted exponential sum. These conditions need only the first candidate and the prefix through v. The relation between v and the extracted C belongs to the second segment. Can a false boundary survive if all late checks are genuine and the early projection retains one missing key with nonzero weight?

## A prefix test for a single missing key

[F1054](../Akita/SlackWeights.lean) bounds a whole random tape. In the actual [weighted reader](../../bench/akita-opening-chain/research/qwen-fold/qa_reads.rs) the first seven coordinates of the final scalar level project V and O. The time, plane and address bits lie outside them. The coefficient mixing a block is fresh. A challenge can occur in many summands. Check that it never occurs twice in one product. Test a single offending fiber by replacing unrevealed field coordinates with one half. Its first zero can then be counted per coordinate even if other messages intervene. Optional corrections need their own coefficient and starting value. Keep the penalty for the primary use of these same draws.

## Scope

Count guarded comparisons and the unguarded transcript separately. Determine the aggregate cost of a fixed list of verifier completions, of repeated adaptive queries, and of adding checkpoints to the extraction argument. Compare targets from 100 to 128 using the exact field order. Do not turn a bound on this lookup into a bound on the entire proof. A corresponding proof of the collision maps for the actual schedule, the other application stages, ring and hash reductions, extractor time and treatment of guessed keys are separate requirements.

## Result and boundaries

[F1368–F1386](../Akita/BinCheckpoint.lean) give a first-vanishing-coordinate argument for a fixed offending fiber. Future selections are set to one half, with the mixer chosen as in the start lemma. A nonempty true sum at that completion gives a reference value. For a single change in one addressed coordinate, the completed sum is affine, even if the same variable appears in many terms. At its first zero at most one sampled value could have killed it. If the primary check loses two field units, charge up to three. This prices a single adaptive draw. Summing over the whole path requires counting its draws.

[O0060](../observations/O0060-shared-draws.md) records actual field coordinates and a conditional budget. The two comparison terms here are added for distinct attempted queries. F1055 uses a fixed discrepancy in a more restricted experiment. A late-table discrepancy cannot simply be chosen at the earlier cut. Under the checkpoint theorem's hypotheses, a two-cut construction would also have to pay the corresponding extraction effort. Its factor in the running time is separate from a field-error sum. In particular, the candidate collision map must identify the same semantics for all five early groups, also when challenged at the sixth. A weak extracted opening, inconsistent labels, and a guessed hash address still require separate handling. The work calculation does not supply these obligations.

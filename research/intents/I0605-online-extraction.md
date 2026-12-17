---
id: I0605
from: [I0599, I0603, I0377, F4037, F4038, F4039, O0305, O0307, E04266, E04267]
keywords: [online extraction, sampling, filtration, replay, conditional probability, matroid, matching input, full-tree cost]
---

# Can an extraction failure be charged when its original query is made?

A small bad set after fixing the rest of a random oracle is insufficient for [two online hits](I0603-two-owners.md). Both checks could be the same equality of two coordinates even though every individual fiber is a singleton. We need a charge whose predicate can be exposed using only the past and independent auxiliary randomness.

## A finite experiment

Fix the complete history before one owner. A trial contains the challenge, fresh randomness for the future and a continuation. The trial qualifies when the original execution selects this owner and its continuation returns an authenticated child. Its cost may correlate with all of those events. Treat the original trial as a distinguished slot and allow h additional independent copies.

For a qualifying original, keep other qualifying trials with independent challenge features, stopping if the original feature enters their span or if enough other features have been retained. To price a match, imagine continuing the extra slots alone to the capacity even after an early match. The terminal span can be computed without the original challenge. Every proper span admits a nonzero annihilator, with the same zero bound as one nonzero polynomial in the feature space. For a univariate polynomial of degree d a list of d distinct challenges suffices. For a single sparse coordinate only one distinct alternative is required.

At slot i the decision to try that slot depends on the other slots before it and the distinguished trial. Exchange those two fresh slots. The work at i, including unsuccessful replays, now charges the original work once for each retained feature. Bound the unresolved mass after h slots by the retention budget divided by h. Use a separate work accounting for the cheap test of whether the same original address was selected. Only matching candidates invoke an expensive recursive continuation.

## Transfer obligations

Compare the [Akita paper](https://opencryptology.org/2026/1983/text), Lemma 10.14, Theorem 10.17 and their proofs, and the [pinned grinding specification](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/specs/transcript-grinding.md#fold-work-decision-and-total-security-accounting). The proposed use of independent future tapes requires chronological ancestry on the selected path, including native challenges, verifier completion and intervening work trials. A resampled history must preserve the selected input. Replaying one address with all other answers fixed describes a different experiment.

Determine which extraction nodes actually need branching. Do not multiply every sumcheck round into a tree without checking whether a binding checkpoint already fixes the child. Retain separate accounts for setup, binding at extractor cost, programmable-oracle simulation and honest completeness. A finite resource bound for one node alone supplies no concrete security level for the reader.

---
id: I0779
from: [I0778, I0560, I0591, I0602, I0615, I0634, I0723, I0725, F0058, F1114, F3776, F3780, F3950, F3951, F4026, F4029, F4030, F5486, F5487, F5488, F5783, O0377, E05502, E05504]
keywords: [Q4Head38, registered integer readout, coarse query, unsigned error lift, exact logits, token ranking, ties, deterministic policy]
---

# Can the actual screen imply the exact top one or twenty?

The [Q40 reader](../../qwen3-4b-proof/src/lead.rs) checks a supplied step s, a coarse radius index e and two nonnegative moment claims. It accepts any coarse query meeting the conditions. A proof relying on a particular nearest approximation, on small empirical logits, or on the author's rule for selecting the exact list would leave an extra assumption.

Use the registered squared embedding bounds, the stage-72 integer norm limit, the signed word range for the coarse query and the modular outputs of the [joined score product](I0725-screen-product.md). Establish the coarse norm before bounding the squared residual. The latter may use almost the whole unsigned interval of the prime field. Recover every listed dot product over the integers. For unlisted entries use the single 20-bit displacement relative to the last kept score. Prove strict exclusion under signed half-up rounding.

Require a sorted prefix only within the exact list. Transfer the reader's decreasing score and ascending ID order to the whole vocabulary. Keep selection by the deterministic reader policy parametric in its ranked input, token position and public inputs. A later theorem should relate these per-row conclusions to the validated token tape, the expected request, the boundary and the two entry points.

[Q4Screen](../Akita/Q4Screen.lean) derives the gained radius 517540608 from the final direction norm and the registered gain ceiling 9984. The first moment lifts below 2560·32768². With the checked step the second is at most (2³²−1)², which fits P even though it exceeds P/2. The signed score bound also covers the i32 cast. [Q4Ranking](../Akita/Q4Ranking.lean) defines a canonical permutation of every token ID and proves componentwise equality to the posted prefix. The result holds for any positive length up to the whole vocabulary. The application uses one and twenty. The inequalities for the registered weights, exact list order and all input modular equalities must still be supplied.

---
id: I0183
from: [I0001, I0125, I0144, I0145, I0148, I0150, I0156, I0163, I0165, I0168, I0170, I0180, I0181, I0182, F0481, F0648, F0649, F0704, F0903, F0904, F0906, F0907, F0908, F1050, F1054, O0001, O0031, O0033]
keywords: [attention rounding, 16-bit overflow, high limbs, sparse blocks, Metal, denominator, range check, Akita]
---

# Can the signed correction table carry both upper words without another public directory?

[O0001](../observations/O0001-attention.md) observed both slacks below 65,536 on real examples. The algebra permits larger values even at the current height. With n identical scores and zero V, the table assigns 127 to every occurrence. The exact answer is zero and the two slacks are 127n and 127n−1. At n = 517 neither fits one low word. This is a local example, not a claim about a particular sequence in the registered model.

[FlashProve §11.3](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-3-attention-segment.md#L398-L456) commits both upper words in ao, using WL for the low limbs and WH for the high pair. Use its decomposition. The [signed Akita slots](I0168-channel-slots.md) already test membership of h+127 in the 255-row table. An occupied block stores h = floor(slack/65536)−127. An omitted block has unsigned carry zero by definition. Do not infer nonnegativity from extraction of a signed source. Check that the low and high membership tests imply the intended integer rounding in the prime field with the actual numerator and output bounds.

## Directory and projection

One flag for each head and block of eight rows selects two slots of 8 × 128 words at T = 1,024. At each layer the first 16 of the 24 forbidden correction masks of the Q/K remainder planes have exactly the required 16 × 128 bits. In the new encoding clear those bits before reading the original correction directory. They must never grant a correction to a remainder plane. Reject other forbidden flags. Assign the pairs after the ordinary slots in a fixed order, check capacity including the 171 reciprocal slots and include their signed values in the existing range proof.

For the slack read, factor the row address into the block index and the low three bits. A dot product over a slot now has the seven channel bits first and three row bits next. Add the known offset 127 only for allocated blocks. Include both signed projections in the existing early correction claim. The new highs change the linear constants of the low slack equations. They leave the coefficients in [F1040](../Akita/SlackWeights.lean) unchanged.

## Trace and limits

Use H+J = 2Z−1 to avoid allocating another tensor for the Metal capture. At the supported height the winning key needs ten bits and the denominator at most seventeen. When the total is wide, send the denominator with the winner and send the full lower slack instead of a packed low pair. Reconstruct the second slack once. Preserve invalid winner and gap rejection. These are private buffers.

Test the boundary, arbitrary contractions, malformed slot assignments, an occupied block of zeros on a full request and additive changes in the public packet. Measure the number of pairs that fit. A fixed slot capacity is a completeness limit. It is not necessary for soundness to restrict a submitted flag to the exact support of the carries.

## Local result

[F1090–F1102](../Akita/SlackCarries.lean) establish the digit lift, rounding, complement, projection and address identities. The pair budget with a existing slots and d adjacent differences is min(floor((20,480−171−a)/2),floor((32,768−a−d)/2)). At smaller supported heights no high part is required. This result concerns H,J. The [score gap](I0184-score-bounds.md) has a separate 32-bit restriction.

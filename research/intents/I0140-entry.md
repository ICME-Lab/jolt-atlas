---
id: I0140
from: [I0001, I0009, I0081, I0099, I0107, I0130, I0139, F0173, F0174, F0175, F0178, F0257, F0258, F0534, F0540]
keywords: [embedding sumcheck, tagged multilinear extension, shared row challenges, soundness bound, affine combination]
---

# Can we derive the initial 32 units when all matrices reuse the 10 embedding challenges?

Compose the [tagged multilinear extension](../Akita/Tagged.lean) with the [difference transcript of I0139](I0139-transcript.md). One unit is 1/q, where q is the size of the field sampled uniformly. Prover messages may depend on every draw already received.

## Error tables

- Embedding differences per input form tables over 10 column coordinates. Share columns and use independent coefficients per input.
- For other errors use the 10 embedding row coordinates r, 10 position coordinates b and 24 range coordinates τ. Matrix product residuals use 20 coordinates from r,b, D digits use all 24 coordinates of τ and each gate relation uses up to 18 coordinates of τ. A particular winner claim or the sum of padding squares when ranges are correct can form a table over 0 coordinates. Assign separate tags per relation. [F0175](../Akita/Tagged.lean) requires only that coordinate assignment be injective within each table. Different tables need not use disjoint challenges.
- Let λ be the tag for merging embeddings. Fix the previously sent inputs and tables. Keep challenges other than the 10 coordinates r used for row checking out of the contents of the remaining error tables. Make those contents independent of r too. Use r for evaluation positions in those tables.

## Cases

If input embeddings are incorrect, count 11 units for column evaluation and coefficients, then 20 units for 10 quadratic sumcheck rounds. Multiplying the surviving nonzero error by λ leaves at most one choice of λ capable of cancellation against any other value.

If only other relations are incorrect, r remains uniform even for arbitrary row sumcheck messages. Allow 25 units for the remaining error becoming zero. Otherwise at most one λ can cancel it with an error introduced later on the embedding side. If both sides are incorrect, use the first argument. We never reason by resampling intermediate challenges uniformly conditional on acceptance.

Whether correct error tables imply the specified inference and whether the implementation provides independent tags and coordinates as modeled require separate study. Computational guarantees for opening and bounds under multiple random oracle attempts are outside this interactive calculation.

## Composition result

See [Entry.lean F0614–F0623](../Akita/Entry.lean). Count the accepting set over a space sampled uniformly from the start, including the merging λ. Types distinguish the order in which prior challenges pass to functions selecting later samples. F0620 proves 32/q and F0621 proves 26/q. Composing with [I0139](I0139-transcript.md), F0622 gives at most 249/q assuming characteristic greater than 9, an error in some table and satisfaction upon acceptance of terminal conditions against true values.

For 1,024 input positions F0623 derives the number m of nonembedding tags and the total m+1,187 field elements. This counts the first 10 embedding coordinates and 1,024 coefficients, 10 shared coordinates, 34 remaining coordinates, m tags, λ and the last 108 elements.

| Claim | m | Tags at merge | Total challenges |
|---|---:|---:|---:|
| 1,001 predictions | 9,509 | 9,510 | 10,696 |
| 1,001 predictions with representatives | 8,484 | 8,485 | 9,671 |
| 1 next prediction | 8,427 | 8,428 | 9,614 |

Do not add the challenge count to the numerator of the conditional bound. To include bias in actual randomness conversion, use a [separate estimate based on conversion calls](I0130-suffix.md).

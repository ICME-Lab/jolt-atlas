# A single quotient for adjacent normalization scores

| Field | Value |
|---|---|
| Status | proposed |
| Target | Integer normalization, overlapping digit intervals and virtual reads |
| Parents | [Affine decoder prices](akita-affine-dictionary.md) and [the earlier discrete radius](../research/intents/I0521-discrete-radius.md) |

## Question

Can a small change in the arithmetic cut the number of shared fixed functions on the two upper words, retain all three 16-bit range checks and allow dense boundary corrections?

## Analysis

Study a rectangle whose last row is one entry longer than the others. Characterize its projections by exact image, including the two missing tails of attainable widths. Use the same word dictionary to encode a nearest direction and a witness for the previous score. Keep the lower word virtual. Pay explicitly for the mixed scores and any range assumptions.

## Validation

Check the interval theorem and its specialization with Lean. Verify both directions of the normalization claim on a declared domain. Compare the changed rule with the previous rounding target on identical inputs. Exclude model quality, authentication and speed claims that do not follow from these arithmetic arguments.

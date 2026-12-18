# Sharp comparison orders for ratio normalization

| Field | Value |
|---|---|
| Status | proposed |
| Parent | [Joint direction encoding](akita-coupled-normalization.md) |
| Scope | Integer arithmetic and address capacity |

## Question

When can a shorter approximation for an integer direction be checked using only the interior cuts? Seek a bound for all positive numerators and all dimensions. Determine whether bounding the output magnitude needs the same precision as preserving every rounded value.

## Analysis

Sum the signed score of each coordinate before transferring rounding. At positive error a tie towards zero may provide the extra unit needed to control the true norm. Use the axis comparison at the outer edge and check the reverse transfer separately. Look for families that reach the boundary. Compare with simply reusing the earlier order from the independent energy test.

## Validation

Prove the implications and counterexamples in Lean. In the original scale band prove modular recovery before applying any condition about the true totals. Check whether a shorter compensation word then suffices. Track public values and table costs separately from arithmetic width.

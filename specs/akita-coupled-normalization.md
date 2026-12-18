# Joint encoding of direction and residual for integer normalization

| Field | Value |
|---|---|
| Status | proposed |
| Parent | [Short rational representative](akita-ratio-representative.md) |
| Scope | Arithmetic and address structure |

## Question

Can one cover the scale band of [I0695](../research/intents/I0695-shift-cell.md) with three 16-bit addresses per coordinate for every row, without a directory, using a unit coefficient on the input and no independent small bound on the result of multiplying that input by the short denominator?

## Design under test

Encode a signed direction h and a source X through their shared integer residual Y=bX−ah. A digit with step s in Y has a corresponding step in h so that the resulting step in X is integral. Include a direction progression with zero step in Y. Use two copies of the extreme codes of an ordinary high digit to enforce the two signed boundary rules. Use the remaining low digit directly from X and the upper addresses.

## Checks

- Prove exact signed membership and coverage on the entire checked direction box. Allow overshoot only with a separate norm argument.
- Derive an unconditional pre-lift bound before testing the public energy. Establish the positive scale and the integer source without using correctness of any cell.
- Account for both ordinary and endpoint digits, the width of each address, public coefficients, extra table outputs and linear projections. Comparisons use the same scale band and complete input as the reference.
- Check arithmetic with Lean and with independent exhaustive small and deterministic synthetic tests. Keep the arithmetic result separate from Akita commitments, protocol soundness, model quality and runtime.

## Alternatives

The direct signed interval with no directory multiplies the source by b. The shifted interval can use a short moment but publishes positions. A separate direction and a public row-specific table of starts can reduce the witness width while increasing table work.

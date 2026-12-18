# Combining gain and range projections

| Field | Value |
|---|---|
| Status | proposed |
| Parent | [Implicit directions](akita-loose-directions.md) |
| Target | Signed fixed-point normalization and finite counting |

## Question

Can a binary product round and short responses share one read of the implicit output? Can row and column bit masks reduce the required public randomness while preserving completeness for all allowed integer inputs?

## Analysis

Use the residual endpoints to supply two field comparisons and a loose bound. Interpolate the two products after binding one curvature. Include the response projection as a linear functional on the current endpoint with a known correction on the jump. First prove the adaptive count for the shared equation, separating the two possible failures. Then specialize to the actual field packet and honest short replies. Compare independent support words, factored masks and deterministic addresses.

## Validation

Check the finite counts, interpolation identities, honest integer bounds, source of each range and assumptions on the order of all data. Verify Lean proof terms and exact parameter arithmetic. Limit cost claims to the enumerated operations. Track outstanding reductions, verification, commitments and protocol composition separately.

# Degree of a single product for two scores

| Field | Value |
|---|---|
| Status | proposed |
| Target | Arithmetic projections of fixed quadratic constraints |
| Parent | [Joint bracket](akita-joint-bracket.md) |

## Question

What is the least possible total degree of polynomial weights for testing two gains per row and one shared energy by one product per coordinate? Permit any number of evaluation variables. Require separation of arbitrary fixed residuals by a nonzero formal polynomial.

## Analysis

First derive the necessary coefficient relation on one cell. Bound how many pairwise nonproportional polynomials can have complementary products equal to one fixed square under two degree budgets. Compare with a signed ternary labelling using positive, negative and unused coordinates. Separate exact degree, number of variables and the zero fraction on a chosen finite grid. Keep range checks and openings distinct from the product bound.

## Validation

Check necessity, the extremal family and its normalization specialization in Lean. Recheck the old complementary assignment and concrete arithmetic on exact synthetic inputs. Avoid attributing any efficiency improvement to an end-to-end prover before the rest of its costs are included.

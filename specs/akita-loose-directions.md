# Removing the local direction range from normalization

| Field | Value |
|---|---|
| Status | proposed |
| Target | Model-independent signed integer arithmetic and fixed-data projection tests |
| Parent | [Local addresses](akita-outward-address.md) |

## Question

Can a short integer projection replace the entire local direction range while preserving the same current output, two signs, permitted retentions and fixed-data error target? Revisit [I0460](../research/intents/I0460-row-divisibility.md) and [I0491](../research/intents/I0491-short-rectangle.md) with the newer pooled energy bound.

## Analysis

First separate the weakest deterministic lift hypotheses from a particular table. Bound the current charge locally when the guard fits and bound the raw energy in aggregate. Derive the current field value from fixed inputs and the two residual addresses. A short representative suffices only if the pooled guard and source bounds recover the integer statements. For a fresh challenge, bound both the honest integer responses and the number of accepting choices for a fixed failing input. Count randomness, projections, response coefficients, extra range tests and the need to authenticate or evaluate each claim.

## Validation

Prove the deterministic implications, honest completeness, conditional counting and any end-to-end fixed-data composition in Lean. Check exact integer constants on both sides of a boundary. Keep ideal sampling assumptions, retries, commitments, performance and protocol-level security explicit and separate.

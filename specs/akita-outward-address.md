# Local addresses for adjacent normalization directions

| Field | Value |
|---|---|
| Status | proposed |
| Target | Arithmetic width, scalar reads and completeness under arbitrary retained sets |
| Parent | [Normalization bracket](akita-joint-bracket.md) |

## Question

Can a fixed local decoder cover every required normalization cell with fewer than three 16-bit positions? Use the old high scale band as a reference. Retain the ability to keep any feasible subset of entries from [I0712](../research/intents/I0712-forced-changes.md). The research target is a mathematical construction for the same output and signs.

## Analysis

Check the difference between independent direction and residual addresses and a coupled encoding. Use axis bounds, signed rounding and the gain from a change at the preceding integer. The range box must decode into valid nearest cells, including unused addresses. Per-row score and guard tests may reject such cells. A virtual range needs its own bound and a justification of modular recovery. Count additional fixed scalar functions of an address separately from address width. Lower bounds need an explicit decoder model and realizable inputs. Explore reusing four-square completion and extremal midpoint arguments.

## Validation

Check Lean proof terms and axioms for the arithmetic results, both signed endpoints, coverage, nonempty groups and any claimed lower bound. Separate logical widths and table functions from committed sizes, cryptographic soundness, speed and inference quality. No model run is required.

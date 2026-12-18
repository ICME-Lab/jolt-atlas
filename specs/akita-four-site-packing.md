# Four-site packing of the normalization comparison

| Field | Value |
|---|---|
| Status | proposed |
| Parent | [Local addresses](akita-outward-address.md) |

## Objective

Match the fixed-decoder lower bound on the full edge interval with a packing that preserves the divisor, the exact current output and arbitrary required retentions. Explore the cost of linear reconstruction when the four low words are virtual.

## Method and checks

Prove range safety across every raw word, completeness of the mixed radix conversion and the field equations for the virtual positions. Compose with the full comparison for a 1024-channel row. Count any fixed tables required to evaluate the projections, and give sufficient hypotheses for any claimed minimum. Use Lean builds and theorem-level axiom checks, with exact integer checks of boundary cases as useful. Avoid interpreting word counts as proof bytes or hardware throughput.

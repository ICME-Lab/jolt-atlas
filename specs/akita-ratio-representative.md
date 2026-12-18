# Exact ratio normalization with a short representative

| Field | Value |
|---|---|
| Status | proposed |
| Scope | Model-independent arithmetic |
| Depends on | [Ratio normalization](../research/intents/I0684-ratio-direction.md), [shifted cells](../research/intents/I0695-shift-cell.md) |

## Goal

Preserve the canonical integer normalization on complete rows including dense half ties. Test whether one small representative of a rational scale, a signed error and the direction itself suffice to avoid publishing individual endpoint positions. The existing exact-ratio method with translated low keys supplies a control.

## Invariants

- The relation defines the same answer for every representation of the exact scale.
- Prove the transfer of both signed comparisons and honest coverage separately. A rational approximation may only change how the predicate is verified.
- Bound each independent integer lift before using consequences of that lift. Quantify any additional assumption on the input source.
- Keep the position count, public row data, table addresses and products distinct. Use Akita for every proposed commitment.

## Evaluation

- Check the one-coordinate assertion and the existence of short representatives with Lean and standard axioms. Include positive, negative and zero directions and zero error.
- Derive a full arithmetic check in a concrete nontrivial band, including field representatives, exact coordinate tests, the moment and honest bounds. Test the arithmetic independently with signed synthetic rows and exact half ties.
- Compare the implicit low key and the two arithmetic presentations. If one needs a wider source bound or more lookups, record it.

## Alternatives and boundaries

A short integer center with an exceptional directory avoids multiplying the source by the short denominator. An exact small denominator can dispense with the approximation step. An explicit energy or a separately justified bound may still be needed for the moment. The exploration does not change a shipped model, implement a cryptographic protocol or infer throughput from the number of arithmetic tests.

## References

- [The half-open certificate](../research/intents/I0684-ratio-direction.md)
- [The integer interval bank](../research/intents/I0548-rectangular-stride.md)
- [Dirichlet approximation in Mathlib](https://leanprover-community.github.io/mathlib4_docs/Mathlib/NumberTheory/DiophantineApproximation/Basic.html#Real.exists_int_int_abs_mul_sub_le)

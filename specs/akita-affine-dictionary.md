# Price a fixed affine dictionary using short probes

| Field | Value |
|---|---|
| Status | proposed |
| Target | The two octal word readers on full alphabets |
| Parent | [Signed directions](akita-octal-reader.md) |

## Question

Which fixed scalar functions of an address are unavoidable, even when the selection of coefficients depends on the public row plan? Distinguish a shared collection from the total number of evaluation sites.

## Analysis

Use one free address and a free constant. Remove the latter by anchoring at zero. Extract the displacement-independent residual from the two outputs, restrict to one address and form integer combinations with triangular probe values. Compare this rank with the fixed eight-function reconstruction. Verify that the supporting plans occur for actual inputs to the integer rule.

## Validation

Check the triangular principle, the explicit probes and the domain of the selected plans with Lean. Exclude alternative encodings, authentication costs, and row-specific restrictions on address support.

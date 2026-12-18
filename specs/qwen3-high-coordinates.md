# Continue the model and trace product checks through their physical high indices

| Field | Value |
|---|---|
| Status | evaluated in run 88 |
| Depends on | [Joined histogram](qwen3-joined-column.md) and [matrix terminal](qwen3-matrix-terminal.md) |
| Scope | Standalone CUDA proof profiles and strict readers |

## Analysis

[The integration question](../research/intents/I0722-axis-composition.md) gives the equations and counts. At the common row and column projection set aᵢ to the sum of all selector contributions to physical tile i, mᵢ to its signed physical evaluation and cᵢ to its authenticated correction. Write Y for the outstanding linear Value claim and q for the old column corner. The input identity is

    G = Σ aᵢ (mᵢ+cᵢ) + qY.

Fix the underlying model, selectors, earlier messages and Value claim before the high rounds. Use two quadratic message fields per axis. At the terminal s of these rounds with corner weight w, require

    G′ = a(s) (m(s)+c(s)) + wqY.

Every selector is affine in the original trace reads. Send m(s), apply the correction, then use a fresh γ to bind this last linear obligation to all earlier ones. For the trace check similarly fold its two factors separately. If L is the physical signed scalar, C the authenticated offset and B the coefficient, the last equality is H′=(L+C)B at that high point. Include public time padding and every carry term. Short high axes have zero factors at all unused positions. Send physical values to native verification at the actual new points. Keep the existing independent high draws for any group whose list is still sent.

## Verification plan

- [x] Compare model only, trace only and both with the joined reference under the same registration. Hold the sampling policy, precision, input lists and device fixed.
- [x] Check transcript lengths, both genuine and mismatched responses, original and vector schedules and both paired suffixes with the matching reader. Include independent controls for the two new terminal equations.
- [x] Price the actual device savings, protocol bytes, reader work and conditional charges. Treat the 4B count as a layout hypothesis until testing.

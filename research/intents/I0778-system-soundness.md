---
id: I0778
from: [I0001, I0009, I0194, I0559, I0599, I0600, I0601, I0602, I0603, I0604, I0605, I0606, I0607, I0611, I0639, I0641, I0648, I0656, I0717, I0722, I0730, I0743, I0744, I0749, F4033, F4370, F5569, O0305, O0311, O0312, O0412, E05500, E05502, E05503]
keywords: [Qwen3-4B-Instruct-2507, Q4Head38, Q4Pair38, acceptance, conditional soundness, integer inference, Akita, Fiat-Shamir, reader]
---

# What does a complete accepted Q4Head38 proof establish?

Use the [frozen scope](../../specs/qwen3-4b-soundness.md) and the [actual entry points](../../qwen3-4b-proof/src/lib.rs). A strict proof for a fixed token request must cover all predictions through the last target and end in the permitted place. The report interface can describe disagreement. Only the request supplied to the reader and the model fixed by the trusted registration are in scope. Keep the public deterministic sampling policy, including its floating operations, fixed. Avoid assuming anything about generation quality or the distribution of activations.

The [previous integration](I0602-strict-chain.md) concerned a different width, direction rule, number of updates and readout. Treat its logical structure as a guide. Check the actual requirements of each lemma against the new reader. Track any necessary assumptions in the final implication, particularly when fixed modular rows, common native candidates or independently sampled application challenges enter the proof.

## Boundaries

* Check the public request and advice, equality of the two paired reports, target indexing, exact leaderboard, deterministic decisions and stopping.
* Establish the registered integer interpretation of every causal layer and of the final direction. Include the hidden head division, ranges and products before using integer order.
* Link the algebraic checks to their common sources. Price the propagation of a fixed error and the chance of repair at each draw. A second lane does not by itself square every error.
* Connect the interactive experiment to the native opening and deployed transcript. Keep unresolved transfers visible. The [original security target](I0607-work-factor.md) needs a bound on work for the entire composition.

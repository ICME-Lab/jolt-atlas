---
id: I0658
from: [I0001, I0042, I0057, I0266, F0058, E04688, E04689, E04690]
keywords: [theorem reuse, Lean proof term, proof dependency graph, inference certificate, mathematical generalization, transfer, external reference]
---

# Which locally used results can remove a repeated inference proof obligation?

[F0058](../Akita/Parity.lean) isolates the last step in many integer arguments. The two candidates may come from unrelated computations. Once both bounds and one residue equality have been established, neither computation appears in the proof of equality. Look for further interfaces of this kind in the [Akita library](../Akita.lean).

## Keep four notions separate

1. Count a use when the value of another Fact contains its constant. Attribute a file by Lean module. Separate uses in the same file and in another file.
2. Check type mentions, generated helper declarations and paths through local results. A lemma can already support many remote results through one local interface.
3. Follow inspiration links to Intents, Facts and Observations. In particular, a result can change a design without ever being invoked by another proof. An Event reporting a completed build is weak evidence.
4. Look for independent proofs with matching mathematical operations after forgetting the names of local definitions. Both a common goal and common proof ingredients can arise for trivial reasons. Check the statements, quantifier order and side conditions.

## Test of a transfer

State the weakest interface justified by the argument. Recover existing conclusions in different modules using that interface and check that the new proofs do not depend on the old conclusions. Identify a case where a weaker condition fails or would charge an extra opening. Finally look for a new application to [the cost of inference proofs](I0001-goal.md). Reuse of proof text alone need not reduce prover work.

Keep the pre-investigation snapshot fixed while testing new Facts. Do not edit independent proofs to increase a reference count.

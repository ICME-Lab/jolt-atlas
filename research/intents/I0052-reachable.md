---
id: I0052
from: [I0003, I0004, I0007, I0013, I0020, I0024, I0026, I0035, I0038, F0001, F0009, F0013, F0031, F0044]
keywords: [reachable values, restricted inputs, Fold collisions, integer inference, state recovery]
---

# Which information and checks can we omit if we restrict values to those reachable in actual inference?

Specify a fixed model, quantization, input format, and operations already verified as correct. Determine the set D of possible tables at a given point and the information L needed later before selecting Fold or digit decomposition. A distribution measured during honest inference places no restriction on a malicious prover's choices. Identify where the proof guarantees membership in D.

The model-independent criterion is that every difference between two points of D invisible to the retained state must also be invisible to L. In practice, fixed weights, rounding errors, token selection, value reuse, local zeros, and rare exceptions narrow this set. Distinguish where we must recover the entire table from where it suffices to determine the output of a later operation uniquely.

For each candidate, record the tables and scans eliminated, the work shifted elsewhere, and the new proof obligations. Use the same integer inference procedure for comparisons. We may freely change FlashProve's proof order and choice of tables.

In the [restricted input theorem](../Akita/Restricted.lean), simply allowing the challenges c, d of two blocks and zero as inputs gives the same response for (d, 0) and (0, c) for a fixed Fold. Small coefficients alone generally do not suffice. This counterexample chooses two inputs after seeing the randomness, so it is compatible with probabilistic guarantees for distinguishing two previously fixed inputs. Conversely, if all blocks except one designated block are fixed, invertibility of that block's challenge suffices for uniqueness.

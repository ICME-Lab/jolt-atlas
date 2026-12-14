---
id: I0055
from: [I0009, I0013, I0037, I0052, I0053, I0054, F0005, F0038, F0051]
keywords: [sparse corrections, Q10, Fold witness, linear substitution, response shortness]
---

# Can we shorten the witness after Fold using only exceptions?

For a fixed model, register only positions requiring high-digit corrections to Q10 weights. Carry information about those coordinates into the next witness and reconstruct the sum of random sparse shifts inside every linear expression using the original response. Without assuming the prover chooses correct corrections, seek a layout that guarantees response shortness for every admissible witness.

There are two distinct goals. Computing the original response from a compressed witness suffices for substitution into the check equations. Recovering the corrections themselves from the response alone requires injectivity over the set of possible corrections. Include the costs of disclosing and binding positions, the verifier's coefficient evaluations, and digit widths and memory in recursion.

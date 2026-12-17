---
id: I0632
from: [I0001, I0614, I0618, I0627, I0629, O0335, F4281, F4285, E04498]
keywords: [absolute sum, signed decomposition, centered quotient, coarse query, exact ranking, vocabulary, parity allowance]
---

# Is the common parity allowance worth a second range word?

In [the centered projection](I0627-short-quotient.md), every entry of 2W−H is ±1. For row B ≥ ‖W‖/2, step s, query C and ‖Y−sC‖≤se,

    |2W·Y−s H·C| ≤ 4seB + s Σ |Cᵢ|.

Instead of Dm with D=ceil(√n) and m=ceil(‖C‖), take a certified upper bound K on the absolute sum. Two nonnegative 16-bit words A and B′ can replace each signed Cᵢ by Aᵢ−B′ᵢ. Bind K=Σ(Aᵢ+B′ᵢ). No disjointness of the words is needed. The honest positive and negative parts attain equality. Lift the sum and the two moments first. Then the centered threshold can use floor((2T−s(K+c))/(4s)). Keep c, the exact leaders, the exception rule and the rest of the vocabulary calculation unchanged.

Use exactly the [same forecast step](I0629-tied-quality.md) to isolate this change. Compare the wire counts including a four-byte K. Also remove the entire parity margin in a cost-only relaxation, retaining exact treatment of leaders and allowing every earlier lower ceiling. This can price a benefit that no valid certificate achieves. If even the relaxation saves little, retain the old moment. Compare this effect with the much larger choice of precision itself. Separate any list saving from the work of a second word, its range witness, late query and new moment.

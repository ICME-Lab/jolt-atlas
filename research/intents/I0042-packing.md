---
id: I0042
from: [I0020, I0034, I0038, I0041]
keywords: [integer packing, prime field, Alg.small_unique, radix, Akita]
---

# How can we reconcile packing 3 integers with the choice of prime field?

Substituting the half-window width t = 2^17 and radix 2^20 into [Alg.small_unique](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/lean/Alg/Range.lean#L150) satisfies the uniqueness condition for Akita's 64-bit prime field. In the 32-bit prime field, the integer encoding of (−99, 4096, 0) equals the modulus itself. Neither result establishes whether that tuple occurs in actual inference.

If we choose a smaller prime field, can we adapt packing to the ranges derivable for each operation and still link each reader's equation, the range guarantees, and Akita's opening after conversion?

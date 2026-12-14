---
id: I0051
from: [I0010, I0034, I0042, I0048, F0007, F0010, F0042]
keywords: [sparse challenges, subring units, irreducible factors, fp64, fp32]
---

# When are differences of sparse challenges invertible in the subring?

Check invertibility directly in the degree-64 subring for fp64 and fp32 among [Akita's prime fields](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/foundations/field-arithmetic.md). For coefficients from −2 to 2, each coefficient of the difference of two challenges has absolute value at most 4. Can this small bound and the form of the factors of X⁶⁴ + 1 show that neither factor divides a nonzero difference? Distinguish this invertibility condition from collision avoidance for packed LLM integers.

## Results

The [Lean proof](../Akita/Carrier.lean) verifies primality of p = 2⁶⁴ − 59 and p = 2³² − 99. In both cases the multiplicative order of p modulo 128 is 32. For r satisfying r² = −1, X⁶⁴ + 1 factors into X³² − r and X³² + r, both irreducible.

Split the difference of two distinct vectors into its low and high halves of 32 coefficients each. If either factor divides the difference, every corresponding coefficient pair a, b satisfies a ± r b = 0, making a² + b² a multiple of the modulus. Both absolute values are at most 4, so the sum lies between 0 and 32, forcing all coefficients to vanish. Thus the difference is invertible and remains so under any ring homomorphism sending X⁶⁴ + 1 to zero.

This part also holds for fp32. Consider the information content of digits separately. Whether different sampler inputs produce distinct vectors depends on the sign and position decoding rules.

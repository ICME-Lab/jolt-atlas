---
id: I0087
from: [I0010, I0012, I0021, I0028, I0080, I0083, I0084, F0058, F0069]
keywords: [V projection, divisibility, random bit polynomials, 2-adic valuation, weighted sums]
---

# Can we remove V quotients from the table when we need only weighted sums?

Form U=a+512−z from the input product a for V and its corresponding remainder z. Weighting U by exponential weights and linking the result to the numerator scaled by 1,024 is insufficient. Every U must be divisible by 1,024. For example, two equal exponential weights allow changes of +1 and −1 to the corresponding z values while preserving the weighted sum.

After fixing the low digits, choose integer polynomials fᵢ, gⱼ for each row and column with b random bits as coefficients. Can 2b−1 short integer quotients show that every coefficient of Σᵢⱼ fᵢ gⱼ Uᵢⱼ is a multiple of 1,024? If there is a violation, divide out the power of two corresponding to the minimum 2-adic valuation across entries and reduce coefficients mod 2. Detect the violation in two stages using the nonzero matrix and the absence of zero divisors in F₂[X]. How much information must be retained depends on the table’s upper and lower bounds.

Deduct the costs of additions, convolutions, extra weight reads and verification degree over the extension field. A single final position may require few weighted sums, but multiple positions in a generated response reference the same V. If the verifier already receives the V quotients, this method eliminates no high digits.

[A conditional difference](I0460-row-divisibility.md) now handles unrelated row denominators and a small numerator derived from a normalized row. It also applies to a common denominator. The old V cost obstacle remains when an extra projection would read the full model again or the high parts are already needed elsewhere.

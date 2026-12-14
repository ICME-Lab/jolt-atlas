---
id: I0079
from: [I0038, I0058, I0069, I0073, I0078, F0069, F0080, F0135]
keywords: [packed digits, quotient decoding, octal range check, Cauchy–Schwarz, multilinear evaluation]
---

# Can a digit table of the same size hold the unrounded values and support the next read?

For each a, use the signed 28-bit value a+512. Add 2²⁷ to make it nonnegative and split it from the low end into groups of 3,3,3,1,3,3,3,3,3,3 bits. Subtracting each digit’s midpoint puts it in Akita’s signed 3-bit range. No digit crosses the boundary between low and high bits, so a linear form in the digits also yields the quotient.

```
e = [0,3,6,9,10,13,16,19,22,25]
a = 1024·18724 + 292 + Σⱼ 2^eⱼ dⱼ
y = 18724 + Σⱼ≥4 2^(eⱼ−10) dⱼ
```

The [Lean proofs of totality, uniqueness and decoding](../Akita/RoundTie.lean) assume sums of squares at most 2²⁴ for each registered weight row and 2²⁹ for the public input. The measured maxima were 13,233,095 for weights and 62,968,490 for sampled inputs. Across the vocabulary, the input maximum was 306,143,727 and 11,478 rows reached at least 2²⁶. Adopting the sample bound would reject valid inputs. The integer upper bound from Cauchy–Schwarz across the vocabulary is 63,649,265.

For the range check, set s=d(d+1) and check R(d)=s(s−2)(s−6)(s−12) with equality weights. Separately, sum s at one-bit positions and d² on padding. When all digits are in range, a single sum of nonnegative terms suffices. [Dropping either condition permits collisions](../Akita/Octal.lean). For example, adding 2 to the digit at bit 9 and subtracting 1 from the digit at bit 10 preserves the whole value while decreasing the quotient by 1.

Use registered W and D to read one random evaluation g of y in original position order. Sum equality weights for the 1,024 positions by ID before passing them to the high digits. Mix in the output with a coefficient ρ drawn after sending g. With L as defined in the [public output equation](I0078-qkv.md), the target is (1024·18724+292)L + ρ(g−18724). On the right, subtract the digit contribution from the matrix product and add the high-digit read, β eq(τ)R and the extra constraints scaled by γ. Degree 9, 22 rounds and a single terminal claim for D suffice.

An independent check generated all 4,194,304 components in order and matched both components of g in the quadratic extension field. Communication was 256 + 3,216 + 71,497 = 74,969 bytes. Public x and IDs take 204,800 bytes. This removes the previous 1,605,632 bytes of public outputs but supplies only a read at one specified point. The comparison must account for connecting that read to the one required downstream and the extra computation from increasing the degree from 3 to 9.

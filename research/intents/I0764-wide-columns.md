---
id: I0764
from: [I0199, I0732, I0740, F1292, F1296, F5507, F5508, F5509, O0408, E05392]
keywords: [wide multiply, unsigned carry, 32-bit product, extension field, H100, pseudo-Mersenne prime]
---

# Which carry chain should supply the existing reduction?

For radix B=2³², split each operand a=a₀+B a₁ and b=b₀+B b₁. Take

    l = a₀ b₀
    u = a₁ b₀ + high(l)
    v = a₀ b₁ + low(u)
    w = a₁ b₁ + high(u) + high(v).

The low product word is low(l)+B low(v). The high word is w. Unlike a sum of two unrestricted cross products, each multiply-add can stay in a double limb. The final high word includes two carries, whose joint bound needs proof. A second candidate uses a direct carry chain to add the two exact products in each prime coordinate. Keep the [existing biased reduction](I0732-fold59.md).

A device compiler may already emit efficient code for the two 64-bit intrinsics, including the low word shared with nearby operations. Check actual arithmetic on boundary inputs and compare generated author behavior on the same H100. Keep the native library, verifier and statement unchanged for the application-only trial. Measure the effect on full proofs, not an instruction count in isolation.

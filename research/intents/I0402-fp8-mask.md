---
id: I0402
from: [I0053, I0063, I0231, I0234, I0265, I0305, I0306, I0310, I0311, I0312, I0318, I0380, I0382, I0392, F1576, F2153, F2154, F2155, F2156, F2188, O0123, O0132, E02405, E02791, E02796, E02797]
keywords: [E4M3, public mask, signed digit, support function, Akita, quantization, FP8, digit convolution]
---

# Can the E4M3 alphabet certify a 128-column Akita product before reading weights?

Use the [Qwen4 FP8 candidate](../observations/O0132-qwen-targets.md) as a source of 128-wide blocks. Consider the [finite E4M3 element definition](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf#page=11) alone, excluding NaN. No agreement about scale format or floating-point accumulation follows from this definition.

## The exact alphabet

In units of 2⁻⁹ a magnitude with exponent e and three-bit mantissa f is f for e=0, and (8+f)2^(e−1) otherwise. Exclude (15,7). This gives 127 magnitudes, 253 signed values and maximum magnitude 229376. Two signed zeros have the same value here. The natural common-unit integer needs 19 signed bits.

- For the [Q10 exception technique](I0053-weight-digits.md), write Z=8C+R, −4≤R≤3, |C|≤28672. Only 24 magnitudes can have nonzero R. A checkpoint can nevertheless consist entirely of such values. This is an alphabet count.
- Splitting the shift exponent at 8 gives Z=c(1+255h) with |c|≤1920 and one bit h. The product needs a reduction or a second digit. Packing the bit into c does not give a linear decoder by itself.

## Exploit the actual digit axis

Use [the aligned image](I0306-digit-axis.md) with radix 32. Decompose a positive magnitude into four digits by repeatedly taking the low representative in [−15,16]. Negate the whole word for negative input. Represent the public base-field multiplier in 13 positions using 12 digits in [−16,15] and a last one in [−8,7]. To represent a field element v choose the canonical integer (v+C) mod p, with C=16Σ_{i<12}32^i+8·32¹², then subtract the digit centers. This gives v modulo p. The convolution fits 4+13−1=16 lanes. There is no negacyclic wrap on this axis. F2156 recomposes its integers and F2155 explains how a registered linear image acts on them.

The box bound 128·23·16=47104 exceeds the symmetric signed 16-bit cap. A deterministic half of the columns needs at most 23552. Can all 128 use a single product? For each public degree h and column j use four consecutive public digits (a,b,c,d) starting at h and going down, padded with zeros. Take the maximum of the absolute values of

    16a, 16b, 16c, 7d, 16a+7b, 16b+7c, 16c+6d, 8c−4d.

Each form comes from an actual magnitude up to sign. F2699 uses a two-vertex certificate to enclose every other digit vector. Denote that maximum by Mⱼₕ. The condition Σⱼ Mⱼₕ≤32767 at every h is sufficient for all rows. If it fails at any h, an allowed row can attain the sum there. One check per common public vector and component covers all layers, blocks and experts using that vector.

The registration must bind the specified digits of the actual finite codes. The test controls integer coefficient size. It does not establish commitment security, other admission predicates, the validity of the public multiplier, or the time to form all products. A block scale changing within the chosen 128 columns breaks the factorization unless separately reduced. See [F2698–F2702](../Akita/FpMask.lean) and [axiom inspection](../../bench/akita-opening-chain/results/fp8-mask/axioms.log).

---
id: I0455
from: [I0001, I0053, I0097, I0100, I0199, I0265, I0443, I0451, F0260, F0261, F0262, F0263, F0264, F0265, F1292, F1293, F1294, F1295, F1296, O0052, O0173, E01010, E03183, E03188, E03208, E03212]
keywords: [Akita, centered 32-bit limbs, delayed reduction, signed contraction, int16, extension field, independent verification, SwiGLU]
---

# How much of the virtual verifier penalty is reversible using short weights?

The [public boundary comparison](../observations/O0173-swiglu-proof.md) saved author time but required fresh matrix products at verification. The earlier [Q10 weight experiment](I0100-limbs.md) used eight signed 16-bit digits in the extension and a certificate on each column to fit the contractions in int32. The 64-bit controls in E01010 and the [short-leaf reconstruction](I0199-short-rebuild.md) suggest a different split for the longer signed dots here.

## Exact signed arithmetic

Let p=2⁶⁴−59, B=2³², C=(B+1)2³¹. For each canonical coefficient x of the extension compute y=x+C, subtracting p only if y≥2⁶⁴. Equivalently add 59 to the low 64 bits on overflow. No comparison against p is required after the addition. Flip the high bit of each half and read as signed 32-bit values to obtain

    a=(y mod B)−B/2,     b=floor(y/B)−B/2.

The result satisfies a+B b ≡ x (mod p). The pair represents x or x−p over the integers. Repeat for the other coordinate. Convert each direction once and keep models and normalized inputs in their existing signed arrays.

For weights w in [−32768,32767] and length at most 65536, each partial sum L=Σwa or H=Σwb has absolute value at most 2⁶². The same bound holds under reordering. Reconstruct using

    L+B H = (L+59 floor(H/B)) + B(H mod B) + p floor(H/B).

The first addend fits int64. The second is canonical. An arithmetic right shift and a low unsigned half implement the floor and remainder for both signs. The post multipliers of Gate and Up belong in the feature direction before splitting. Folding a wide weight directly into a 16-bit operand would invalidate the bound.

[Lean proofs](../Akita/SplitContraction.lean) and [axiom report](../../bench/akita-opening-chain/results/split-contraction/axioms.log) check the integer identities, the product bound including both minimum signed endpoints, and the reduction modulo p. These facts do not bound a product of two arbitrary extension elements.

## Decision test

Apply the same split to the normalized input, Gate, Up and Down contractions. Compare against the unmodified field reader on both proof modes and every [fixed pair](../observations/O0173-swiglu-proof.md), with the same catalog and raw proof bytes. Separate parsing and registration from the warm arithmetic. An improvement in the public reader does not establish a new PCS cost for a committed model. The unchanged proof should also survive a change of author if the source projection uses the same identities.

## Assessment

The [same-packet reader comparison](../observations/O0180-split-contraction.md) cuts terminal time by about 85% in both modes. Warm time falls to 22.6% of the original virtual reader and 24.5% of the activation reader. The absolute virtual penalty is now about 36 ms. Use both updated readers as controls. The next model question is whether the contraction is needed at the reader at all. [I0456](I0456-routed-ffn.md) gives a candidate reduction to registered model points. Its prover work and Akita response must be counted.

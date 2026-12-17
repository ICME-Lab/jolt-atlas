---
id: I0616
from: [I0001, I0118, I0172, I0220, I0294, I0295, I0465, F2045, F2047, F2048, O0319, O0320, E02400, E02402, E04388]
keywords: [weighted lookup, public dictionary, Cauchy terminal, quadratic extension, norm, finite differences, verifier time, prefix sums]
---

# Can the verifier check both pole terms without listing either column?

The [row experiment](../observations/O0320-final-read.md) brought verification below 300 ms. Its largest remaining phase is the weighted lookup. Revisit the [small denominator reader](I0220-direct-bins.md) and [rectangular method](I0294-cauchy-terminal.md) for the current [dictionary](../../qwen3-proof/src/dictionary.rs). Each terminal uses the same 18 bit coordinates but has a separate claim. Retain all 25 equations on the device path. The residual supports an algebraic transformation after the terminal point is fixed, independent of how it was sampled.

For key x, write D=(a−x)(b−x), N=(c−x) conjugate(D) and Q=D conjugate(D). Over the quadratic field Q is a base scalar. Check that every live Q is nonzero, including entries with zero weight and zero label. Equal poles are permitted away from the dictionary. For any affine progression of unit stride in x, N has degree at most three and Q has degree at most four. The imaginary offset in the gap alphabet is constant. Conjugation fixes every integer stride in both alphabets.

## Local operations

Start a short contiguous piece with four N and five Q samples. The two forward difference ladders update by addition. Accumulate the weighted rational part as a numerator and base denominator. Test by cross multiplication without divisions. Irregular public tails use the same reduction with direct factors. Label runs in a block use differences of equality prefix sums. Partial blocks ignore padding even at a formal pole. A pole at any actual endpoint must still reject.

## Control

[Earlier work](I0295-dual-evaluation.md) gives a sublinear alternative on a complete rectangle. For the current 2²² core preserve the offset of 2¹⁷ inside the first 2¹⁸ block and return all 17 affected components. Split the equality weights at 11 bits. Use all low weights on each contiguous 2,048-key row and apply its repeated high weight. Recover each pole separately and mix according to the original line, taking the single-pole expression if the two poles coincide. Compare work with a direct pass and test repeated poles, empty pieces, arbitrary tails, zero tags, the archived proofs and the current experiments. No change to model, transcript, author or public data is required.

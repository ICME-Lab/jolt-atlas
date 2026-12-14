---
id: I0135
from: [I0001, I0073, I0094, I0098, I0111, I0114, I0115, I0116, I0117, I0124, I0127, I0128, I0129, I0133]
keywords: [Akita inner commitment, 3-bit witness, negacyclic convolution, Chinese remainder theorem, NTT, Metal]
---

# Can a 3-bit witness reduce the transforms in Akita's inner commitment?

At 1,024 positions each request needs a digit commitment. The public matrix coefficients a are 64-bit, but their operands w are integers in [−4,3] encoding the Q10 inference conditions in radix 8. Compute just the Akita A matrix product by an equivalent method. This permits a comparison with weight registration, range checks, the outer B matrix, Fold, the opening scheme and the verifier all fixed.

## Related methods

- [Harvey's modular arithmetic](https://arxiv.org/abs/1205.2926) permits lazy reduction of intermediates within 32 bits for a modulus below 2³⁰.
- [GPU NTTs](https://arxiv.org/abs/2012.01968) and [kernel fusion](https://arxiv.org/abs/2109.14704) suggest ways to reduce writeback between stages.
- The local akita-cuda files commitment_math.cuh and commitment.cu (5c9cb0010026c78c972e894175a43ea9774af5ad) split the fixed matrix and reuse the input NTT. With the same two moduli, investigate when the ordinary high and low 32-bit halves of each A coefficient suffice. This split leaves the proof protocol intact.

## Computation

With D=1,024 and 4,096 ring elements per block, one signed convolution coefficient has N=2²² terms. Let M be the product of m₀=1073692673 and m₁=1073668097. For a=a₀+2³²a₁, each limb output zᵢ has magnitude at most N·4·(2³²−1), and twice that bound is below M. Thus products modulo X¹⁰²⁴+1 under the two moduli uniquely determine the integer zᵢ. Reconstruct only the 1,024 output coefficients. Finally reduce z₀+2³²z₁ modulo the original prime 2⁶⁴−59. Applying these two moduli to the 12-bit model would require a separate bound.

Compared with three moduli, this saves one input transform and raises the per-frequency product count from 3 to 4. Include matrix pretransformation and workspace in the comparison. Check all public bytes against the ordinary upstream commitment path and run independent verification.

## Implementation and comparison

See the [integer reconstruction conditions](../Akita/Inner.lean) and [Akita call site](../../bench/akita-opening-chain/research/qwen-fold/inner.rs). The external replacement covers only the 3-bit inner matrix product with ring dimension 1,024, 4 blocks and 1 row. The [GPU transforms](../../bench/akita-opening-chain/research/qwen-fold/inner.metal) share the input transform across the high and low matrix halves. Transform A once per modulus at the start and read the 6 MiB input table directly. Submit at most 16 tables at a time and reuse the input workspace. The host performs the inverse transform, signed integer reconstruction and final reduction.

The [comparison records](../../bench/akita-opening-chain/results/qwen3-fold/inner-checks.log) cover 246 tables with vocabulary representatives, 270 for the original 1,001 predictions and 198 for the 8 predictions through the first stop. Each table yields 4,096 coefficients. Across each run, 12 coefficients in total were recomputed directly from the original negacyclic product. The complete commitment over all tables matched the ordinary upstream computation. The 4 files covering reduction, opening and public values also matched the reference in each run. The direct coefficient check was a sample.

Timing includes A transfer and transformation, inverse transforms, reconstruction, the outer operations and upstream checks. The difference measures the entire move from the ordinary upstream path to the M3 Pro external operation. There were no timings for a three-modulus GPU implementation or another device. The [comparison in I0137](I0137-rational.md) separates the GPU effect from early determination of extrema.

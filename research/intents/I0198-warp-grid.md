---
id: I0198
from: [I0001, I0033, I0096, I0102, I0142, I0152, I0154, I0164, I0178, I0186, I0192, I0196, F0406, F0726, F0733, F0829, F0830, F0831, F0832, F0833, F0834, F0835, F0836, F0837, F0838, F0839, F0840, F0980, F0981, F0982, F1020, F1024, F1204, F1259, O0006, O0028, O0048]
keywords: [CUDA, warp, bandwidth, register pressure, sumcheck, coalescing, small values, finite difference, round batching, product tree, low-bit witness]
---

# Can three product rounds share a single warp-sized input without changing any challenge?

[Speeding Up Sum-Check Proving](https://cs.nyu.edu/~zd2131/papers/26-speeding-ccs.pdf#page=8) studies multi-round grids. [I0164](I0164-product-leaves.md) computes two rounds from nine signed statistics per eight words and two known endpoints. [I0096](I0096-residency.md) considers the traffic cost of restoring from short inputs. [The previous accelerator comparison](../observations/O0006-opening.md) and [zkDuel](https://arxiv.org/pdf/2610.37710#page=3) give reasons to count more than table entries. The [GKR hardware study](https://arxiv.org/pdf/2612.11503#page=6) consumes an initial table while creating it. Treat this fusion as a competing reference. The [FlashProve row-cell kernels](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/engine/products.cuh) use GPU slabs. Their workload differs from these raw scalar trees.

## Make the data width a design variable

Use eight adjacent pairs of unsigned 16-bit words per tile. Coordinates bind least significant bit first. A tile is inside a single shifted segment, with the same z used on every leaf. Ten large or small local range trees and the one padded state tree supply realistic shapes. Require at least three local rounds outside any [joint suffix](I0196-shared-suffix.md). Keep every challenge after its original message. Preserve all endpoint and projection checks.

For a product of two affine interpolants, use the two Boolean endpoint products and the product of their differences as the three coordinates. Tensor this basis through three variables. Of 27 entries, 19 include at least one difference. Each such entry is independent of z. The eight Boolean products need two references, one for each value of the fastest coordinate. Subtract that reference within each set of four. Each of the six differences takes only the difference of the raw products and the difference of the pair sums since the square of the shift cancels. This gives 19+12 = 31 signed integer statistics.

The reference is not an unknown witness. For each first bit, the verifier already holds the preceding terminal endpoint after averaging the last two axes at their old weights. Use the difference between the new and old weights on each of the other three corners to recover a changed evaluation. Equivalently, combine two old nine-statistic grids, two new differences of shifted products and a nine-statistic grid of unshifted differences. A future coordinate is averaged over its Boolean endpoints. It must not acquire a curvature term until its actual round. After the third draw revisit 16 words to reconstruct two extension values. Never assume a challenge is nonzero.

## Costs to distinguish

One 16-word group spans exactly one aligned 32-byte sector under the [CUDA access model](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory). A warp has 32 lanes. The coincidence suggests distributing moments across lanes. It proves neither full coalescing for a specific instruction nor high occupancy. Compare a load per lane with an explicit transpose, reductions within and across warps, registers, spills, kernel boundaries and temporary partial sums. [Hopper limits](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html) are ceilings. Distinguish requested bytes, physical memory traffic, elapsed time and cached data. Count reruns of word generation, not just visits to already prepared words. Include a two-round control fused with the next message and a control which replays raw words instead of writing the second-round result.

A reduction of CUDA workspace does not imply faster generation. Neither a CPU replay nor a GPU kernel alone establishes a speedup for the full request or parity with FlashProve.

## Device comparison

[O0051](../observations/O0051-warp-grid.md) compares the same restored field values and messages on an H100. It separates arithmetic and storage from the remaining transcript and proof work.

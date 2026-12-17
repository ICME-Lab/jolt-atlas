---
id: I0613
from: [I0001, I0419, I0562, I0580, I0585, I0599, I0604, I0611, F2803, F3788, F3789, F3794, F4128, F4129, F4130, F4131, F4132, F4133, F4134, F4135, F4136, F4137, O0029, O0036, O0262, O0309, O0312, O0316, O0317, E04348, E04349, E04350, E04351, E04352]
keywords: [Qwen3-0.6B, CUDA, proof length, interval code, head energy, virtual distance, paired verification, centered mass, range projection]
---

# What does an exact reduction in public rows cost in a complete CUDA proof?

Compare the [two intermediate protocols](../../specs/qwen3-row-cost.md) before charging the full hidden-root circuit. All previous public equations that move inside must have a new authenticated source. Keep the same shape, request, number of lanes, registration and supplied targets.

## Attention

In each live row two 448-entry regions of a trace plane hold the low and high words of the shift plus 2³¹. A second plane holds u = 4096−total and v = predecessor−4097. Derive both slacks with the same masked lookup as the output. Change the weighted value read to its difference from the diagonal. Verify the transposed weight on the future columns and the current row, including nonzero diagonal padding in the reflected triangle construction.

## Head intervals

Publish the band k and the exact odd-step index c, or the direct floor root at k=0. For a nonempty energy interval [L,U) from the [earlier directory](I0562-head-directory.md), commit two unsigned upper words a and b. Require four word memberships

    a, b, S−L−65536a, U−1−S−65536b.

After the range check the only read of S has the difference of the two low-word coefficients. Use this particular projected energy alongside the causal score projection in the existing moment sum. The together-bound scalar is taken out of the outstanding linear target before any fresh moment tests. Omitting an independent energy target is valid only if every subsequent use of the divisor depends on the public interval and every occurrence of S goes through that linear read.

The guarded rotary comparison also has a cost. Put four successive words in the same range group. Use the direct guard for d<65536, accepting an irrelevant bounded high word, and the complement of the upper digit otherwise. Preserve the full preimage of every accepted shift and root even on short prompts. Quantify total bytes, GPU latency, verifier work and residual disclosures separately.

---
id: I0610
from: [I0001, I0412, I0413, I0418, I0425, I0432, I0443, I0457, I0459, I0523, I0530, I0532, I0533, I0539, I0584, I0608, F2694, F2739, F2741, F2742, F2744, F2745, F2746, F2748, F3143, F3144, O0137, O0241, O0313, E02846, E02848, E04311, E04312, E04314]
keywords: [Qwen3-4B-Instruct-2507, SwiGLU, fixed point, rank one quantization, weight calibration, energy bound, model opening, panel allocation]
---

# What can one pair of signed Up and Down coefficients retain at a fixed residual scale?

A virtual [SwiGLU](I0443-virtual-swiglu.md) channel has a fixed Gate address. Its Up value is never rounded separately. The channel acts by the scalar label times an outer product of its Down column and its Up row including the input norm gain. Reciprocal rescaling of the two weights preserves this real operator. After discretization both scales can be chosen independently under a single product objective. They disappear from the registered computation.

At normalized input scale 256 and label scale 256, use a product of two signed word vectors at combined scale 2¹⁸ to contribute directly to the same 2³⁴ prefix as the two-face construction. Define alternate label choices in the same units. Rounded codes need fresh integer envelopes. Compare the one-pair construction with the actual mixed term retained by the [two-face rule](I0539-two-faces.md), including rounding of both table outputs.

## Revisit the phase grid

[ProductGrid](../Akita/ProductGrid.lean) fits an outer product on two independently constrained sets by one scalar sweep. [GridSweep](../Akita/GridSweep.lean) gives a box oracle and a directional rejection. With 2560 coordinates on either side, sweeping to the signed word cap can still be expensive. Try enumerating both sides only until a cutoff derived from a known feasible solution. For an optimum below this cutoff on at least one side, evaluate the opposite optimum on demand. Check the zero vector, tied slopes, clipping and all scale factors. Separate the correctness of this search from its quality as a proxy for inference.

## Budget panels by value

At 512 channels per panel there are 684 panels across 36 layers. A simultaneous permutation of Gate and Up rows and Down columns is free in real and exact integer arithmetic without intermediate saturation. Charge the two extra panels only for channels that benefit. What additive objective makes a sorted panel allocation legitimate? Does the ordering survive the [cross terms](I0459-channel-gram.md) on held-out rows? Measure the two separately. A smaller static model may still take more proof time if it creates extra reductions, heterogeneous reads or commitments.

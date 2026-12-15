---
id: I0254
from: [I0001, I0170, I0236, I0239, I0244, I0246, I0253, F1597, F1598, F1599, F1646, O0092, O0099, E02074, E02075]
keywords: [Akita, trace opening, packed slots, relative address, trace planes, public mask, private dispatch, layer verification, multiple points]
---

# Can one Akita opening bind all trace inputs of a layer to 24 separate client checks?

[O0099](../observations/O0099-early-inputs.md) eliminated the dependency on a late input query at the cost of increasing the list of local values. The count products, high corrections and early input reads all have their own times. Fix the local trace by a commitment before the first lookup challenge. Require its digest in the request transcript. Use a fresh combination of the high correction and the four to seven input evaluations after they are fixed. Check the resulting trace identity before releasing the layer. This step would relate those values to a single committed source. The source must still be constrained to the correct integer trace and linked to adjacent states.

## Feature and time

Take 1,024 features and 1,024 times per plane. High corrections use G = 2048 y + H for Q and K and G = y otherwise. Here y is the rounded output, H the aligned high part. At live sites the correction is an affine function of G. Put the dummy constant into the public term. For the router restrict the public row equality vector to the first 128 rows before multilinear extension. This lets other data occupy later rows. Keep the rounded outputs, the three small ordinary inputs, the selected normalized input and the SiLU values. The down inputs are pointwise products of SiLU and the already present up outputs, before interpolation. The transpose of rotary mixing acts through a known time vector.

The new [address order](I0253-early-inputs.md) factors a selected input into its feature weight and a product of seven terms reading the routed address bits at Boolean time. Put those bits at router rows 128 to 134. The [local reduction](I0239-trace-inputs.md) needs degree three in each feature and degree ten in each time coordinate, including the two down factors. Fold features first. At the time terminal read each routed bit at its own Boolean row and the common time. At a non-Boolean time apply the product to the seven extended reads. Multiplying before interpolation can change that result.

## One opening for many points

Group all signed digit planes across the 24 slots. Write their one-dimensional ordinal as a pair of a physical polynomial index and an address of k bits. Each physical polynomial uses ten time, ten feature and k address bits. For a given recipient the claims on the time-contracted polynomials P are values vⱼ at points xⱼ consisting of the requested feature and address. Bind all vⱼ before drawing independent λⱼ. Run a quadratic sumcheck

    Σⱼ λⱼ vⱼ = Σ_b Σⱼ λⱼ eq(xⱼ,b) P_{index(j)}(b).

This is valid even if addresses vary within the slot or the same polynomial is read at several points. With a common sequence of draws across slots the final openings are identical. Use [the binary transcript tree](I0246-shift-opening.md) for path verification. If the time point itself varies, the same identity works with ten additional rounds and a substantially larger prover table. Charge the 24 paths and the individual point values. Count entries by the real physical degree, commitment and response layout, including any padding. Distinguish planner estimates from measured proofs.

The trust boundary includes the correctness of the local witness as an integer operation, the head, public multiplicities, membership constraints, and the end-to-end challenge schedule. No zero-knowledge property is intended for the diagnostic. A later verifier must check all transitions and the final requested prediction.

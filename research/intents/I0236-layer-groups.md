---
id: I0236
from: [I0001, I0031, I0103, I0141, I0171, I0205, I0225, I0227, I0230, I0235, O0045, O0082, O0085, E01977]
keywords: [Maverick, Akita, multiple commitment groups, projection, layer streaming, challenge order, fold response, trace lifetime]
---

# When does retiring a few layers at a time repay the extra model responses?

The single model point amortizes opening costs. The [diagnostic](I0235-integer-products.md) gives the verifier trusted projections and selects the points even before inference. Once the prover supplies the trace, drawing these coefficients before fixing the trace would leave its residuals adaptive. Keeping every raw product until a final draw would require 474,162,917,376 bytes at eight bytes per entry, after combining the two down contributions. The [compressed weights](I0234-compressed-registration.md) and the rest of the trace are extra. These are costs of representations, not lower bounds.

## Two schedules with local challenges

Partition the 48 layers into consecutive blocks with k dense and k routed layers. Include the head in the last block. Keep the same input and output conventions. A verifier for one slot follows its chain of incoming and outgoing states. Each boundary needs one authenticated value shared by its two users, or an explicit equality check with both tables fixed before the check. The embedding, the exact nonlinear equations and the output rule remain obligations.

Fix that slot's trace for a block and its outgoing state before drawing new time, row, layer and destination weights. Use the same draws across slots in that block. Complete the local product reduction and authenticate the local reads. A future block may depend on the prefix, so assess soundness conditionally on each prefix. A public proof must bind every slot to its index, model registration, input and neighboring blocks. A claim of extra memory saved must account for the last user of every table, including its own Akita response.

1. Complete a separate model opening before releasing each block. Weights that remain resident until the response can serve inference, projection and response together.
2. Retain the model partials and inner images. Collect the different points into one [grouped Akita opening](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/advanced-relation-layouts.md#multiple-commitment-groups) and regenerate each block for its response after the last group. A shorter proof need not reduce this second traffic or the total response.

Compare both with the single point and with regenerating the trace. Measure the model component first. Use contiguous row pieces and concatenate the routed gate and up input columns in identical order. Do the same separately for the down pieces. For the other pieces keep singleton families. Count slack from padding, projected columns and retained partials, not just polynomial count. Evaluate schedules through the pinned Akita planner and validate the catalogs. Compare the cost of additional groups to the actual live trace eliminated. Keep comparison by peak bytes, total work, verifier cost, durable state and transmitted bytes separate.

## Local arithmetic and the whole chain

Let c be the capacity of a polynomial in 1,024-column slabs. Each of sixteen routed gate and up pieces has 640k slabs. Share the full polynomials for that piece. For remainder w put h = c/gcd(c,w). A run of h successive pieces then fills an integer number of polynomials. If h divides 16, repeat this run in the same column order. Give piece (i,j) the tag aᵢ bⱼ, with i the repeat and j the place within it. Put aᵢ on the weight and bⱼ on the local input. The full and residual parts use the same product of tags. Keep down tags identical for both contributions. Use additional independent tag coordinates for unrelated destinations. A sparse grid of tag pairs can leave unused cells zero. No two distinct residuals may receive the same pair. Concatenating arbitrary tags that vary with the column after opening would run into [F1555](../Akita/ScaleScreen.lean).

At k = 1 and c = 1,024, h = 8. Ten polynomials serve sixteen pieces in two repeats of five polynomials each. The local side needs five families for these ten. The five routed down pieces share one more family. The remaining 485 slabs fit one singleton in a block without the head. Using 512 instead gives one full group of 16 and four residual polynomials sharing a second input. The two different geometries can have different Akita costs.

[F1588–F1592](../Akita/LayerGroups.lean) prove the permutation equation, a fixed-slot interactive bound of (d+2+2r)/q for residual arity d and r column rounds, and the effect of linking the end of one block to the start of the next. The first false state is already determined at that block's checkpoint. If a block is correct, condition on its entire random tape and proceed with the same budget. If it is false, any accepted execution has to pass this block. With at most sixteen layers, 1,024 time and 1,024 row positions per piece, d ≤ 24. Up to twenty rounds give at most 66/q for a specified wrong final state. The number of blocks does not multiply this bound.

This uses a certificate of a fixed false residual for every incorrect transition. One way to apply it to the linear part is to assume the nonlinear and boundary equations hold with authentic endpoints throughout. One still needs to address their errors, all adaptive extensions of the witness, extraction, registration, and the actual Fiat–Shamir transcript. The calculation does not supply a security level.

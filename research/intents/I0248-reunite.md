---
id: I0248
from: [I0001, I0230, I0236, I0239, I0247, O0087, O0094, F1583, F1584, F1626, F1627, E02044]
keywords: [block commitment, layer streaming, partial sumcheck, common row, routed projection, time weights, Akita]
---

# Can independent layer checkpoints still share one model opening?

[I0236](I0236-layer-groups.md) accounts for a separate model point per block. Keeping one global point seems to require a second inference because the time coefficients depend on the terminal of a lookup proof, which depends on commitments to the local trace. Instead complete [the seven row draws](I0247-row-sum.md) as each block finishes. This gives a local row point p_b and determines both kinds of time vector. Sum away time before moving on. The remaining model matrices are fixed and occupy disjoint slab addresses across layers.

## Sufficient data for one more reduction

For two layers per block and a fixed client, split the projected outputs at each physical row i into three parts.

- N_b(i) includes all products with separate model columns except the down outputs. Absorb the time weights, layer factors, piece factors, rotary coefficients and ordinary multiplier as required. Include the last head once in the final block.
- G_b(j,i) has sixteen roles j for the routed gate and up pieces. Use the same masked input on each of the sixteen matrices.
- D_b(j,i) has five roles for the down pieces. Count shared and routed products together at the output. Their separate input vectors must still lead to the same output coefficient. Pad unused roles with zero.

At the boundary a block has a scalar equal to

    Σ_i eq(p_b,i) [N_b(i) + Σ_j g_b(j) G_b(j,i) + Σ_j d_b(j) D_b(j,i)].

Here g and d absorb the particular role weights at that terminal. If there are two down sources with different layer weights, push those scalar factors into the contributors before adding. Require the routing roles within G to differ only in g, as in the [normalized leaf](I0245-normalized-leaf.md). Carry along the time-projected inputs. A direct layout uses 22 × 1,024 extension elements per block per client for the output arrays. Across 24 blocks and 24 clients this is 207,618,048 bytes. Release the local time arrays after these and the input projections have been produced.

## Common model point

Bind every incoming scalar and local statement before selecting a fresh mixture over blocks. Reduce the mixture by one quadratic sumcheck over ten physical row and four role coordinates, using a public marker on role zero for N and repeating N along the role direction. At the final point (x,y), all three families use the same row x. The two routed families have the same piece weights eq(y,j) for all layers. The factors from p_b, g_b(y) and d_b(y) are block scalars. Apply them to the appropriate disjoint input segments. Direct down inputs must also include eq(y,j). Keep every client's local claims separate in the common transcript.

Check exact equalities at all 24 slots, including unused roles, the final head, zero projections and the physical W13 layout. Compare the real 14-round overhead, retained data, total proof cost and verification against the per-block alternative in [O0087](../observations/O0087-layer-groups.md). The output arrays only help the prover. Soundness must follow from the actual terminal values. Determine how to authenticate the late evaluations of the input segments, when their trace witnesses can be retired and which commitments must precede the block challenges. A successful conditional model reduction alone would leave those questions open.

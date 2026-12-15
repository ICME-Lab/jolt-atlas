---
id: I0226
from: [I0225, I0016, I0026, I0027, I0031, I0103, I0111, I0142, I0223, F0636, F1531, F1533, E01908]
keywords: [Akita, routed experts, model projection, common point, dyadic partition, partial evaluation, prover memory]
---

# Which model layout can serve dense routing with independent verification?

Use the [official integer matrix list](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md#3-weights-and-quantization-scales). Keep Emb separate. In the [small construction](I0142-roomy.md) the other matrices use 512 by 512 tiles. Their column reads are shared and every tile supplies a terminal value. At full size the number of those values, the length of each projected input and Akita's physical block layout are three different costs.

## A second axis after row contraction

Split output rows into pieces of size h, each with its own destination and tag. For equal h, concatenate the input columns of all these pieces to form one long index u = (piece, input). There is no restriction on its lookup map into the original matrices. It can include separately indexed expert columns whose destination is the same. Give a final shard zero columns as necessary. The projected weight and input for slot s are

    P(u) = Σⱼ a(j) W(j,u)
    Xₛ(u) = tagₛ(owner(u)) Σₜ bₛ(t) xₛ(t,u).

Each verifier derives its own local x, including the selection mask and the router equations. The verifier need not see a peer's routes. A correct projected output is Σᵤ P(u) Xₛ(u), by [routed regrouping](../Akita/Routed.lean). Run a quadratic sumcheck over all bits of u within each shard, including former tile bits, using the same coins across slots. The terminal model claim is W(a,r) when a is the equality table of the row point. One polynomial per shard suffices. Leaving the shard index outside the sumcheck requires one terminal value per shard. An independent binding condition on the local residuals and on the common openings remains essential.

For a width such as 5,120 compare padding to 8,192 against disjoint groups of 4,096 and 1,024. The split repeats the input projection but removes padding. Every addend of a sum rounded once, in particular the shared and selected down products, must use the same output partition and tags. Different groups may need different opening points. Dense X is an explicit implementation to price, even though repeated input factors could later be factored out. A policy of omitting experts has to account for support in the entire batch and for whether the corresponding submatrix has its own commitment.

## What is being screened

Count exact matrix positions, live vectors in a simultaneous dense layout, and independent Akita roots under signed registration for candidate shard sizes. Use the small result to check counts. Keep public intermediate integers, upstream validated catalog estimates, on-device occupancy, source traffic and actual measurements distinct. Pin the archive's policy and use measured rates only to compute conditional budgets. Never assume that all stored files are resident or that a surviving budget is freely available to the next phase.

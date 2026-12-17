---
id: I0584
from: [I0001, I0053, I0083, I0086, I0099, I0103, I0111, I0119, I0226, I0456, I0535, I0565, I0575, I0578, I0579, I0581, I0582, I0583, F0180, F0256, F0356, F0369, F0406, F0431, F0432, F0436, F0438, F0439, F3113, F3852, F3888, F3889, F3893, F3901, F3902, F3903, O0279, O0280, O0281, O0282, E04094, E04097, E04098, E04101, E04102]
keywords: [Akita, tile axis, registered model, common point, endpoint transpose, affine query, public correction, grouped opening, Qwen3-0.6B]
---

# How large should one column of the registered model be after the shared channel?

Revisit the [sixteen tiles per polynomial](I0111-columns.md) used with Q10 and the [extent question](I0226-model-extent.md) for Maverick. The [earlier catalog](I0578-width-catalog.md) fixes 20 axes per column. Under the [new projections](I0583-qkv-guard.md) up to 737 square tiles can share one model endpoint. Their coefficients can still depend on private H queries at that point. A larger polynomial changes the setup, per-request scans, root dimensions, partial evaluations, recursion and the number of returned values. The number of logical model entries is unchanged.

## After the row and channel challenges

Fix registration, all masks and trace sources, all incoming messages and the model row and channel coordinates r,q before acting on the tile selector. Include every multiplier from an earlier check, including the independent tests on the projected operands. Let aₜ denote the coefficient of tile t in the resulting single scalar. In the current setting it is a known affine expression in previously fixed trace reads Xᵤ. It need not be supplied as a free parameter. Let mₜ denote the signed registered short matrix at r,q, and cₜ an authenticated additive point correction at the same location. Any previously factored public scale, offset or known diagonal has its own prescribed contribution. Only factor a diagonal after its own cubic check. The target is

    Σₜ aₜ (mₜ+cₜ),    aₜ=bₜ+Σᵤ Pₜᵤ Xᵤ.

Retain the underlying matrices until the tile draw, as required by [the earlier kernel obstruction](I0119-weight-basis.md). A linear summary formed before the coefficient was known can lose an entire direction. For independent scalar claims fix all of them and apply a fresh combination first.

## Trade more columns for more coordinates

For k≥0 partition the tile list at registration into groups g of 2ᵏ slots j. Give every unused slot a zero matrix, correction and selector. Use a single Akita column per group, with low channel bits, then row and then slot. Check the full concatenated logical model and padding against its registered identity. In each of k quadratic rounds fold the selector and corrected value as separate multilinear tables over j. At slot point s this leaves

    Σg (Σⱼ sⱼ a(g,j)) (M_g(r,q,s)+Σⱼ sⱼ c(g,j)).

Here sⱼ are equality weights. Every cross term is required. In particular the additive high part is paired with the new selector. It must follow the same permutation and projection as its matrix. If the high correction was removed by a separate query before the slot check, charge that original query instead. Check the actual registered Akita values at the prescribed point before using them to define the final linear trace query. For each Xᵤ this query has coefficient

    Σg (M_g(r,q,s)+Σⱼ sⱼ c(g,j)) Σⱼ sⱼ P(g,j,u).

Thus unresolved trace terms remain linear and no arbitrary split among packed columns is necessary. Each added coordinate costs two transmitted extension elements and at most two exceptional values conditional on a fixed false sum, using the ordinary quadratic argument. If a group uses fewer bits, delay its total through the unmatched rounds on a corner as in [I0575](I0575-deferred-updates.md), then use the shared suffix. Never rely on an opening of a single weighted summary to attest a different model identity.

For negative k split a tile on its highest row coordinates between shorter columns. Recover the original value from the returned pieces with the omitted row equality weights, then apply its mask. This uses more outputs and no new draws. Apply the same decomposition to all public corrections.

## Decision rule

Compare actual validated Akita schedules before choosing a hardware experiment. Count all padded digit scans, summed root and recursive outputs, setup field elements, application scalars and estimated payload. Reordering columns alone can change which values the GPU has to retain or revisit. Test any promised timing gain in CUDA with the same logical operands and independent verification. The extra dimensions are useful only with the correct late trace obligations. A 737-tile comparison is still conditional on the [rounding and head constraints](I0559-connected-claim.md).

The larger sweep is deferred while integrating the selected model and verifying its complete request. Reopen when the actual split or setup work is material, with the 20-variable registration as a control.

[F3904–F3908](../Akita/ModelExtentGrid.lean) and the [axiom audit](../../bench/akita-opening-chain/results/model-extent-grid/axioms.log) check a corrected slot and a delayed scalar, a missing cross term, recombination of shorter columns, and the final trace query including a separately projected scale.

---
id: I0411
from: [I0406, I0408, I0409, I0410, F2726, F2730, F2731, O0135, E02814, E02822, E02837, E02839]
keywords: [calibration, Gram matrix, diagonal majorizer, reconstruction error, fixed point, signed mass, correlated input]
---

# Can the signed budget optimize what a projection actually does on inputs?

Consider one feasible block of weights with current signed codes p. Let r be the actual vector of residuals on a fixed sample, including all frozen coordinates, previous integer inputs and any chosen target. Let X be the change in those outputs per unit change in the block. This is an affine stage before any new output rounding. Include fixed physical scale factors in X. For a candidate z and v = z − p,

    ‖r + Xv‖² − ‖r‖² = 2gᵀv + vᵀGv,
    g = Xᵀr,    G = XᵀX.

This formulation allows a BF16 teacher on different inputs from the integer model. It captures correlations between columns and error already present in the current activations. Earlier work on [rounding](https://proceedings.mlr.press/v119/nagel20a.html), [reconstruction](https://arxiv.org/abs/2210.17323) and [quadratic upper bounds](https://web.eecs.umich.edu/~fessler/papers/files/arxiv/15/mcgaffin-15-ado-v2.pdf) motivates testing the signed coefficient cap here.

Set Dᵢ = Σⱼ |Gᵢⱼ|. Then vᵀGv ≤ Σᵢ Dᵢvᵢ² by bounding each symmetric pair. Choose tᵢ so Dᵢ(pᵢ − tᵢ) = gᵢ. A zero Dᵢ implies the corresponding column of X vanishes, so any target works. The change in

    Σᵢ Dᵢ (tᵢ − zᵢ)²

upper-bounds the change in the true sample loss. The [price tests](I0409-mass-prices.md) give a global minimum of this surrogate within a single symmetric budget. The initial p must fit the same budget. Recompute r after a move. With strict decrease and finite total capacity, the procedure cannot visit the same block configuration twice while other parameters remain fixed. It may stop well before the global minimum. Floating-point code needs to check the actual loss or include numerical slack.

When [repartitioning the mask](I0410-mass-axes.md), output rows can be part of the chosen axis. For a block changing at most one entry in each independently measured output, columns of X have disjoint support. The inequality becomes equality. In the compact Qwen layout account for the two and three horizontal tiles of the output and down projections. Alternatively freeze all but one of the overlapping entries and subtract the frozen cost.

[F2735–F2738](../Akita/CalibratedMass.lean) and [axioms](../../bench/akita-opening-chain/results/calibrated-mass/axioms.log) cover the general quadratic bound, change formula and feasible priced move. A loss reduction applies to one set of inputs, one affine stage and a fixed teacher. It implies no change in downstream accuracy, discrete decisions or test loss.

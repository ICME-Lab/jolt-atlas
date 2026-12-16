---
id: I0459
from: [I0001, I0406, I0411, I0418, I0431, I0432, I0443, I0453, I0454, I0458, F2735, F2736, F2737, F2738, F2795, F3093, F3094, O0142, O0170, O0178, O0179, E03199, E03249, E03250, E03251, E03253, E03254]
keywords: [SwiGLU, channel calibration, Gram matrix, joint reconstruction, covariance, ridge regression, Down projection, distribution shift]
---

# Where does the isolated channel score lose predictive power?

The [affine replacement screen](../observations/O0179-affine-channels.md) reversed a calibration ranking. A similar reversal motivated the [causal Gram calculation](I0418-phase-gram.md). Before adding predictors to the inference relation, separate discrepancies in the score on new inputs, correlations, the actual size of each output and the effect of errors reaching later layers.

## What to measure before feedback

Hold every normalized input fixed to the reference v16 trajectory. Let E be a matrix of changed minus original activated products on these rows, and D the original Down map for the affected columns. For one layer, before the output rescale,

    ‖E Dᵀ‖²_F = Σᵢⱼ (EᵀE)ᵢⱼ (DᵀD)ᵢⱼ.

The [earlier calibrated projection](I0411-calibrated-mass.md) gives the one-column case. F3143–F3144 sum the identity over output channels. The diagonal is the exact score used in the earlier selection, evaluated on the new rows. Its change from the training score occurs before any Down coupling. The off-diagonal sum is the difference between joint and diagonal losses. Even a small aggregate difference can hide large terms that cancel. F3149 gives a two-unit reversal independent of any shift in the inputs.

F3145 separates coherent error in the mean output from centered fluctuations. Compare the whole error with the actual reference output. Report both pooled and per-layer relative values, since one layer or one position with a large scale can dominate either pooled energy. Calculate the first position separately and keep all supplied prediction positions, including any stop target.

## Reconstructing the joint output

Let X be a shared matrix of available features, for example the retained activated products. Use a target E₀ of removed activated products. For a feature-by-removed matrix B put E=XB−E₀. If the columns solve

    Xᵀ E + λ B = 0,

then for every downstream vector d they satisfy Xᵀ(E d)+λ B d=0. F3146–F3148 give, for every update v,

    ‖E d+X v‖² + λ ‖B d+v‖² − ‖E d‖² − λ ‖B d‖²
        = ‖X v‖² + λ ‖v‖².

For λ≥0 the solution remains optimal in each output direction. One can solve directly for the 1024 corrections in output coordinates or apply D after the per-unit fit. No invertibility of D is needed. This applies to a common feature set and penalty. It does not imply optimality for the unit-specific slopes in [I0453](I0453-affine-channels.md). For a snapped solution the right side measures the excess penalized loss on the calibration inputs only.

Having only retained products as features allows the fitted correction to be absorbed into the registered Down weights. [WLR](https://www.sciencedirect.com/science/article/pii/S0893608026003023) is a related structured reconstruction. [ZipLM](https://arxiv.org/abs/2302.04089) relates selection to inference cost. Here price the actual change in occurrence blocks, the Akita layout, signed weight bounds and the quality of the complete new integer function. Unchanged H as an extra feature can be useful but adds another map and opening. Compare against a control at the same mask size. Use disjoint data to choose and confirm a correction.

[Lean module](../Akita/ChannelGram.lean) and [axiom report](../../bench/akita-opening-chain/results/channel-gram/axioms.log) verify the finite identities, without a model of downstream propagation.

## Assessment

[The frozen-position diagnostic](../observations/O0181-channel-gram.md) puts the calibration shift ahead of aggregate off-diagonal terms in this example. A few selected units account for most of the diagonal loss. First obtain calibration histories closer to the intended workloads and a separate generalization screen. A joint least-squares recovery fitted to the original windows alone could miss those same units. Keep the Gram correction as an inner optimization on the selected short grid.

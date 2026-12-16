# Recurrent gate slices from two official base checkpoints

Use Python 3.12 and NumPy 2.5.5. From here, with WORK an empty scratch directory on the first run, run

```sh
set -eu
mkdir -p "$WORK" "$WORK/results"
python3 -B inspect_gates.py "$WORK" "$WORK/results"
python3 -B summary.py "$WORK/results"
python3 -B masks.py "$WORK" "$WORK/results"
```

[inspect_gates.py](inspect_gates.py) uses the public [9B index](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/model.safetensors.index.json) and [35B index](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/model.safetensors.index.json). It requests shard headers and strict HTTP 206 ranges only, merging contiguous needed ranges up to 2 MiB. No model code is run. No checkpoint, complete layer or raw tensor is stored in the repository. Use fresh scratch per revision. The [manifest](../../results/qwen-gates/slices.csv) lists the pinned revisions, exact half-open ranges, shapes and SHA-256 of the index, header after its length and tensor. Compare digests on replay. The byte totals exclude headers and indexes. The files include F32 A_log for 9B. Use the recorded dtype of each tensor.

## Gate and norm interpretation

Use zero-based text decoder layers and value heads. Set z=exp(A_log) softplus(a+dt_bias)/log(2) and β=sigmoid(b). For each head inspect z at a=b=0 and count zero rounded ticks at F=2⁸,2¹²,2¹⁶,2²⁰. Threshold is the a logit where z=1/(2F). It is specific to that head and grid. This is a diagnostic on a prescribed input. The cosine relates the two raw rows in weight space.

The real projection radius per input stream is √(width·Σ(aᵢ(1+wᵢ))²), with w the input gain parameter and aᵢ the projection weight. Use one stream on 9B and the mean of four such bounds on 35B, allowing arbitrary component gates in [0,1]. The reported lower and upper log₂ decrements use double precision. For every vanishing 35B Q10 a row the [integer checks](../../results/qwen-gates/reset.csv) use the exact dyadic values of the components. With Q=2¹⁴⁹, sum_q596 is Q⁴ times the sum of squared gain-weighted coefficients. Peak_q149 gives the largest absolute coefficient in units of 1/Q. The comparisons and strict endpoints are integer operations. See [the exact inequalities](../../../../research/intents/I0420-gate-reset.md). The Q/K gains use 1+weight and the first 64 coordinates rotate. The recurrent output gain is the raw 128-element weight shared over heads of its layer.

[summary.py](summary.py) pools the energy before reporting relative Frobenius errors, with ties upward. The [summary](../../results/qwen-gates/summary.csv), [per-head values](../../results/qwen-gates/heads.csv), [per-layer grids](../../results/qwen-gates/projections.csv), [Q/K norms](../../results/qwen-gates/norms.csv), [output gains](../../results/qwen-gates/output.csv) and [pooled grids](../../results/qwen-gates/grids.csv) contain no prompt data.

## Akita grouping

[masks.py](masks.py) rechecks tensor hashes. Stack the recurrent layers in natural order, pad the layer count to 32 with zero layers and use shape (32,2,32,width) in row-major order. Order roles a then b. Axis zero is the low column bit. Each fixed subset of eight or nine axes gives the input of a single [common action](../../../../research/intents/I0310-common-columns.md). Use the [signed digit rule](../digit-budget/README.md) on the unmodified directly rounded weights and price the full independent public digit box in each group. The count includes zero padding. Digit_cap bounds the place magnitude over the whole interval of codes within code_cap, including codes absent from the checkpoint. Universal_fail uses the sum of masses to rule out every permutation under that fixed expansion and sharp box. If it is zero, a good permutation may still be hard to find.

See [all masks](../../results/qwen-gates/masks.csv) and [scope](../../../../research/observations/O0146-qwen-gates.md). Price any inner packing and public data before transferring the results to a proof.

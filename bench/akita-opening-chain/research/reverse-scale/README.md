# Reverse scale and three precision schedules on fixed Q10 rows

Use the saved Q10 inputs and [gain setup](../small-norm/README.md) for the nine earlier histories and p1001. With NumPy and the same local files run

```sh
set -e
mkdir -p ../../results/reverse-scale
python3 -Bu scan.py "$ROOT"
```

[The script](scan.py) checks the original input and gain maxima, full energies and all integer rounding inequalities. It uses the [four rules](../../../../research/intents/I0509-reverse-scale.md) on X and all original gains without propagating any replacement to the next stage. The all row has 57 stages per case and v=64. The last-five subset repeats five attention inputs of p1001 with v=32. Thus this subset is separate from all.

Error uses binary64 on the unmodified row. Initial is the peak Euclidean norm of N/q−V, final the peak for Y−V, and RMS is over individual output coordinates. Count a forced site when r≥65536. The bytes column packs each interval index at the row's full width, without separate row tags because the width follows from the rule and S. A set bit or a nonzero index can disclose a rounding region. The terms column counts distinct gain or signed shift factors per row, one for the reverse rule. The columns charge input terms in the corresponding per-stage column contractions, both families on stages that use both. They are algebraic counts under a separable evaluation of a public matrix.

See the [full per-stage data](../../results/reverse-scale/steps.csv) and [per-request and pooled results](../../results/reverse-scale/summary.csv). This experiment omits protocol timing, other proof data and an evaluation of generalization.

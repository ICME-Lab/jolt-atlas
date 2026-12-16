# I0518 — early time contractions

Use the [isolated complete proof experiment](../centered-normalization/README.md), same macOS machine, Akita checkout, signed schedules, registered files and working directory. Compare the original author action prove with the additional action gram. They use the same [input packing and verifier](../centered-normalization/main.rs). The alternative contracts [signed rows in groups of four](../centered-normalization/gram.rs), folds a small number of public column terms and restores the ordinary computation at the [late join](../centered-normalization/sum.rs).

For the saved measurements the verifier is the original executable built from the preceding version of centered-normalization. Build that version independently or use the verify action of the new executable, which takes the same dense reader path. In the following commands OLD is the path to that original executable and WORK is the same absolute parent as for the preceding experiment. Keep all runs sequential. Do not run other timing workloads in parallel.

```sh
set -e
d="$WORK/centered-normalization"
b="$WORK/lane-gram"
mkdir -p "$b" ../../results/lane-gram
export CARGO_TARGET_DIR="$b/target"
nice -n 16 bash ../centered-normalization/build.sh "$AKITA" "$b/build"
nice -n 16 python3 -Bu pairs.py "$CARGO_TARGET_DIR/release/centered-norm" "$OLD" "$d"
```

[The driver](pairs.py) runs four pairs at each length and mode, alternating which writer goes first and changing the order of the modes. Each member is checked by a separate reader. Use a scratch directory with the same private data and public pins as registration. No model file is an input to the reader. For each pair the comparison checks SHA-256 on the signed commitment, side, response and reduction, then separately records equality of the opening and complete packet. All sizes and environment conditions use the original definitions.

In [pairs.csv](../../results/lane-gram/pairs.csv), one means equal. In [trials.csv](../../results/lane-gram/trials.csv), warm is the sum of author phases including the witness and opening, excluding setup and input file operations. The fields prefixed v_ are the independent reader. The time_channel field excludes rebuilding the public binary weight vector, charged to transpose in both paths. RSS uses bytes. Within each mode [summary.csv](../../results/lane-gram/summary.csv) uses the median of the four paired ratios, plus minima and maxima.

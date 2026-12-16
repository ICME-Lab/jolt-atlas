# Sharing evaluations at two or four leaves

Use the [v16 public FFN conditions](../swiglu-proof/README.md) and [constant suffix files](../constant-suffix/README.md). Put the isolated Akita checkout in AKITA and the existing scratch parent in WORK, both absolute. Run in this directory with an absolute CARGO_TARGET_DIR shared across sequential builds. Use Python with NumPy and hashlib.file_digest.

```sh
set -e
unset AKITA_QA AKITA_QUARTET
here=$PWD
out="$here/../../results/quartet-proof"
d="$WORK/quartet-proof"
p="$WORK/swiglu-proof"
mkdir -p "$d/pairs" "$out"
export RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
bash ../constant-suffix/build.sh "$AKITA" "$WORK/constant-suffix/build"
bash build.sh "$AKITA" "$d/build"
cd "$d/pairs"
python3 -Bu "$here/run.py" check "$d/build/author" "$p/probe" "$p/plans" "$out" 21 "$WORK/constant-suffix/build/compact"
nice -n16 python3 -Bu "$here/run.py" time "$d/build/author" "$WORK/swiglu-quality/v16" "$p/plans" "$out" 21 "$WORK/constant-suffix/build/compact"
```

The [implementation](quartet.rs) uses both old poles for the true rational lookup. The shared path evaluates two short base-shift polynomials per pair and reproduces every original byte. The quartet path binds a domain tag in every paired reduction, exchanges the two projections at the old poles and their high coefficients, then uses [one fresh evaluation](../../../../research/intents/I0465-pole-transfer.md). The verifier selects the required schedule before parsing. In both cases unused leaves have weight and key zero. These changes are confined to an isolated copy. Use the virtual mode only.

The correctness fixture has 137 live inputs with signed extremes. The first transfer starts after b²−6 extension words in the first tree of depth b. Count four root words, 2d+3 words for each full upper depth d=1 through b−3 and 2(b−3)−1 words before the cut. Change one byte in each of the following sixteen words separately. Also try the shared reader, a changed opening and a trailing byte. Restore the packet and reverify. The fixture run contributes no timing.

In the timing run, use six orders rotated over the same 64 supplied sequences with four Rayon workers. Each author and reader uses a separate process. Check each original proof digest, both commitments, side bytes and range transcript against the compact reference. Compare ratios of means using 30,000 paired resamples of requests. The first/last subsets condition on the relative order of each pair. Both schedules expose the same public input and output arrays and the same exceptional addresses. This measures a stage proof with no change in task accuracy.

Run `python3 -B audit.py ../../results/quartet-proof` from this directory after the timing sweep. [The check](audit.py) matches every shared packet and all side hashes to the prior compact run, checks the 10752-byte reduction difference in every quartet and recomputes the paired ratios from individual trials. The [distributions](../../results/quartet-proof/distribution.csv) use sample standard deviations and include unrounded bytes.

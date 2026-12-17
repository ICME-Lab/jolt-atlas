# Four rational checks on the same virtual FFN

Use the [public v16 FFN](../swiglu-proof/README.md) and the [constant suffix controls](../constant-suffix/README.md), including the stage plans, probe, 64 inputs, control packets' hashes and registration. Set AKITA, WORK and CARGO_TARGET_DIR to the absolute directories from those instructions. Use a Python with NumPy and hashlib.file_digest. In this directory run

```sh
set -e
unset AKITA_QA AKITA_QUARTET PROBE_MODE
here=$PWD
out="$here/../../results/probe-cost"
d="$WORK/probe-cost"
p="$WORK/swiglu-proof"
mkdir -p "$d/pairs" "$out"
export RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bash build.sh "$AKITA" "$d/build"
cd "$d/pairs"
nice -n16 python3 -Bu "$here/run.py" check "$d/build/author" "$p/probe" "$p/plans" "$out" 21
nice -n16 python3 -Bu "$here/run.py" time "$d/build/author" "$WORK/swiglu-quality/v16" "$p/plans" "$out" 21
python3 -B "$here/audit.py" "$out"
```

[The installer](install.py) patches a scratch copy. [The reduction](probe.rs) leaves the shared two-pole packet intact. Each new method binds the selected mode after the histogram commitment and before drawing the parameters. The independent mixture uses two extension poles a,b. The constrained method (bias) takes b=t−a using a fresh base t. Both use a fresh uniform mixture in the extension for the numerator. The cubic uses two extension draws per attempt for three prime-field coefficients, discarding the unused last coordinate. It rejects on failure after 256 attempts. It draws the two extension coefficients of the monic quadratic numerator after accepting the polynomial. The same code runs on both sides. Check the ideal conditional bounds in [I0540](../../../../research/intents/I0540-cubic-probe.md), [I0541](../../../../research/intents/I0541-cubic-sampler.md) and [I0542](../../../../research/intents/I0542-probe-round.md) separately.

The upper tree combines rational children. The last projected round uses the constant suffix until the short tail is small. In particular a padded key and weight of zero still give a nonzero denominator. Recover the true weight and key at the last point and check both via the original public reduction. Interior roots and projections precede the next draw. Challenge selection, retry logic and table evaluation run in the measured proof and verification paths.

The Python gcd oracle generates samples for the isolated Rust tests. For the separate signed fixture change one byte at each root word, two coefficient positions after (b+1)² extension words and each terminal. Also change the reader mode, opening and last packet boundary, restoring and rechecking the accepted packet each time. The first full block has b=10+ceil(log₂ inputs) variables.

For timing use a different process for every author and reader. Cycle through all 24 orders with four balanced positions in each group of four. Include initial setup, reading and writing in wall time. Warm time uses an independent elapsed clock around the calculation, excluding those three. The difference from the phase sum is shown as unattributed in the distribution file. Each request must match the former shared digest, with equal side data, commitment bytes and range transcript throughout the four methods. At depth b the cubic adds 84b extension words to the reduction, while the final opening can change length under new challenges. [The driver](run.py) draws 30000 paired resamples per comparison and subset with NumPy seed 3649. [The audit](audit.py) rechecks sizes, references, the gaps between phase sums and warm clocks and the individual progress rows behind all ratios. The results are local diagnostics, with no inference beyond the tested statement.

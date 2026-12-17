# Registration of the deferred output projections

Use the same BF16 model and scratch WORK with [vocabulary weights](../vocabulary-proof/README.md) and [public X and D](../tied-terminal/README.md). Run here under Python 3.12 with NumPy and assertions enabled.

~~~sh
set -eu
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$WORK/deferred-updates"
"$PY" -B register.py "$MODEL" "$WORK/deferred-updates" ../../results/deferred-updates
~~~

[Registration](register.py) checks the checkpoint, tied Q10 weights and archived matrix digests. In scratch, weights contains only the uncorrected tail in (block, inner, channel) order, signed little-endian i16. Bounds contains the corresponding input limits in (block, inner) order, signed little-endian i64, with filename `bounds`. [Model digests](../../results/deferred-updates/model.csv) identify both files. Per-time source_bits adds one sign bit and the magnitude's bit length per coordinate. This uses separate bounds before packing. The prefix table records the norm of the coordinate envelopes, including the floor of its Euclidean norm. The resulting statements are conditional on the assumptions in [I0575](../../../../research/intents/I0575-deferred-updates.md). See [O0276](../../../../research/observations/O0276-deferred-updates.md) and the [axiom audit](../../results/deferred-updates/axioms.log).

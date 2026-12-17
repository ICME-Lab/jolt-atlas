# One attention weight in Qwen3-0.6B

Reproduce [once24](../short-prefix/README.md) first. Retain its fixed histories, BF16 control, native stage library and task caches under the same WORK. Use Python 3.12 on Apple silicon with the same MLX dependencies. QWEN is the pinned local checkpoint and TEST is the original Wikitext test parquet required by the shared loader. The separate test.parquet link in the working directory supplies the pinned GSM8K questions.

~~~sh
set -eu
d="$WORK/one-weight"
r=../../results/one-weight
mkdir -p "$d" "$r"
ln -s "$WORK/short-prefix/test.parquet" "$d/test.parquet"
ln -s "$WORK/short-prefix/stage.dylib" "$d/stage.dylib"
export HF_HUB_OFFLINE=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=4
"$PY" -Bu quality.py "$QWEN" "$TEST" "$d" "$r"
"$PY" -B paired.py "$r"
"$PY" -Bu audit.py "$r" "$d" "$QWEN" >"$r/audit.log"
"$PY" -B paths.py "$r" "$d" "$QWEN"
~~~

[Quality](quality.py) changes the model only in memory and checks the modified position. Use a fresh scratch subdirectory for a different checkpoint, environment or set of source files. The source digests in digests.csv describe the original checkpoint before replacement. The fixed rows include the actual little-endian i16 O digest after each substitution. The per-input local differences use units of 2⁻³⁴. Clamp the one coefficient to −2048 for clip. Omit stores −384 as the actual value. Zero assigns zero. All copied inputs are reconstructed separately on each arm.

[Paired](paired.py) takes 50000 whole-history draws under seed 2979, weighting by the number of targets within each draw. Read the [fixed results](../../../../research/observations/O0278-one-weight.md) separately from task generations. [Audit](audit.py) repeats decoding and interval checks using the old reference. The accuracy denominator includes every question. The same column in the task summary refers to complete streams relative to BF16 and same_once compares with once24. The fixed unchanged_policy count compares all selected tokens at the supplied prefixes with the once24 decisions.

[Paths](paths.py) pairs completed streams by question and compares first differences and numeric answers. See the [task results](../../../../research/observations/O0287-one-weight-tasks.md).

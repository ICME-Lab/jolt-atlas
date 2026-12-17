# Replaying a public terminal on the registered vocabulary

Use the [fixed 64 histories](../short-prefix/README.md), unchanged [reader and registration](../vocabulary-proof/README.md), [score traces](../connected-claim/README.md) and [incidence certificates](../star-opening/README.md) under one absolute scratch directory WORK. AKITA is the same b2a2506 checkout used for the original proof. PY is the Python 3.12 replay environment with MLX. MODEL is Qwen3-0.6B revision c1899de289a04d12100db370d81485cdf75e47ca. GSM is the original test parquet. Run here on Apple silicon with the native library and fixed input caches from the earlier replay.

~~~sh
set -eu
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864 HF_HUB_OFFLINE=1
d="$WORK/tied-terminal"
o="$PWD/../../results/tied-terminal"
mkdir -p "$d" "$o"
"$PY" -Bu replay.py "$MODEL" "$GSM" "$WORK/short-prefix" "$o"
unset CARGO_TARGET_DIR
bash build.sh "$AKITA" "$d/build"
"$PY" -Bu known.py "$WORK/vocabulary-proof" "$WORK/connected-claim" "$o"
"$PY" -Bu panel.py "$d" "$o"
"$PY" -Bu controls.py "$d" "$o"
~~~

[Replay](replay.py) records signed output updates before the final division and sums them in reverse order. It checks the entire residual identity and the exact normalized prefix from the prior statement. Each request starts with the three little-endian u32 values item, prompt length and target length, followed by the complete u32 token list. The live length excludes only the last target. Append a signed i64 divisor per live row, then two dense signed i64 matrices of width 1024, final residual X and total update D. Their difference exposes the token embeddings. These inputs remain in scratch. The [source records](../../results/tied-terminal/sources.csv) give their lengths and SHA-256 digests.

[Both processes](terminal.rs) check the divisor crossing, lift, normalization and stop position. The [joint reduction](owners.rs) aggregates each repeated ID after chronological weighting. The extra row has its own tag and uses the channel point. The explicit and mixed methods bind different domains. The model-free reader uses the original registration. The reported wire bytes exclude the public input. The separate policy replay checks the predicted tape at the supplied prefixes. Local author timings overlapped other jobs and are diagnostic only.

[Observation](../../../../research/observations/O0271-tied-terminal.md) · [Conditional results](../../../../research/Akita/TiedTerminal.lean) · [Axioms](../../results/tied-terminal/axioms.log)

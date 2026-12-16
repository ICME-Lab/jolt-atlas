# Compressing constant suffixes with the same bytes

Use the [public v16 host environment, fixtures and catalogs](../swiglu-proof/README.md). Set WORK to the absolute working parent containing swiglu-quality/v16, swiglu-proof/plans and swiglu-proof/probe. AKITA points to the same patched Akita source used for the original author. Keep the two binaries in separate files. The shared cargo target is reused between sequential builds.

```sh
set -e
unset AKITA_QA
here=$PWD
d="$WORK/constant-suffix"
out="$here/../../results/constant-suffix"
p="$WORK/swiglu-proof"
mkdir -p "$d/pairs" "$out"
export RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CARGO_TARGET_DIR="$d/target"
bash ../swiglu-proof/build.sh "$AKITA" "$p/build"
cp "$CARGO_TARGET_DIR/release/swiglu-proof" "$d/literal"
bash build.sh "$AKITA" "$d/build"
cd "$d/pairs"
python3 -Bu "$here/run.py" check "$d/literal" "$p/probe" "$p/plans" "$out" 21 "$d/build/compact"
nice -n16 python3 -Bu "$here/run.py" time "$d/literal" "$WORK/swiglu-quality/v16" "$p/plans" "$out" 21 "$d/build/compact"
```

[build.sh](build.sh) installs the [compressed tree](suffix.rs) into an isolated copy using [install.py](install.py). Start with 64 equal blocks of rows per pole. Keep every block that intersects the live prefix. Omitted numerators stay zero and the per-pole omitted denominators square at each step. Include their exact contribution to the endpoint, with the old branch when the prior weight is zero. Return to the original dense schedule before mixing the high tile coordinates. [I0451](../../../../research/intents/I0451-constant-suffix.md) gives the argument.

[run.py](run.py) pins all source data and compares packet and side bytes under each mode before passing the result to the original reader. The 137-row fixture timings are excluded. For each of 64 real requests, alternate engine order by request and reverse it for the other mode. Alternate mode order every two requests. Each author covers the entire request, and each reader runs once per matched pair. Retain the matched files in private scratch for an independent reader comparison after both timed author processes have ended. No concurrent benchmark or inference job is needed. Report 30,000 paired bootstrap draws over requests with a fixed seed. The smaller-time count uses strict inequality.

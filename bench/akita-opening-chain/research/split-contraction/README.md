# Verifying retained v16 packets with signed halves

Prepare the fixture, retained packets and ordinary reader from the [constant suffix comparison](../constant-suffix/README.md). The test uses the same Akita checkout, v16 binaries and catalogs. Keep the original reader outside the release target directory.

```sh
set -e
unset AKITA_QA
here=$PWD
d="$WORK/split-contraction"
out="$here/../../results/split-contraction"
p="$WORK/swiglu-proof"
c="$WORK/constant-suffix"
mkdir -p "$d/reader" "$out"
export RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CARGO_TARGET_DIR="$c/target"
nice -n16 bash build.sh "$AKITA" "$d/build"
cd "$d/reader"
nice -n16 python3 -Bu "$here/compare.py" check "$c/literal" "$p/probe" "$p/plans" "$out" 21 "$d/build/split" "$c/pairs"
nice -n16 python3 -Bu "$here/compare.py" time "$c/literal" "$WORK/swiglu-quality/v16" "$p/plans" "$out" 21 "$d/build/split" "$c/pairs"
```

[build.sh](build.sh) substitutes [partials.rs](partials.rs) in a scratch copy of the original public-stage implementation. It splits every field coordinate into two centered 32-bit signed halves, accumulates short products in signed 64-bit lanes and reconstructs only at the end. The signed bounds and carry identities are in [I0455](../../../../research/intents/I0455-split-contraction.md). Run the ten tests before building the independent reader.

[compare.py](compare.py) uses the fixed [trial driver](../swiglu-proof/trials.py) for catalog pins, stage digests, malformed fixtures and measurement. It checks the retained proof hashes before and after each reader pair, includes no new authors in the timed runs and alternates order within each mode. Close other benchmark and inference processes during the timed comparison. See [O0180](../../../../research/observations/O0180-split-contraction.md) for the paired results and limits.

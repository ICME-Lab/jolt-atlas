#!/bin/bash
# Usage: local.sh ROOMY_BUILD ROOMY_TRIAL WORK OUT
# ROOMY_TRIAL is the unmodified public trial tree assembled by I0142.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
base=$1
trial=$2
work=$3
out=$4
p=$work/local
export PYTHONPATH="$trial:$src/../roomy" PYTHONDONTWRITEBYTECODE=1
export RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$work/target}"
ulimit -s 65520
mkdir -p "$out" "$p/keys" "$p/public"
python3 -B "$src/prepare.py" "$base" "$work/build"
for f in kit manifest.json inputs; do ln -s "$trial/$f" "$p/$f"; done
ln -s "$trial/keys/matrix.i16" "$p/keys/"
build_pair() {
    PAIR_PIN=$1 cargo +1.99.1 build --manifest-path "$work/build/Cargo.toml" --release --locked --bin pair -j 3
    cp "$CARGO_TARGET_DIR/release/pair" "$work/pair"
}
build_pair unregistered
(cd "$p/keys" && "$work/pair" plan && "$work/pair" register > "$work/pin")
cmp "$p/keys/matrix.akita" "$trial/keys/matrix.akita"
cmp "$p/keys/registered" "$trial/public/registered"
cp "$p/keys/registered" "$p/keys/joint.akita" "$p/public/"
build_pair "$(cat "$work/pin")"
cp "$work/pin" "$out/pin.txt"
python3 -Bu "$src/pair.py" audit "$work/pair" "$p" "$work/proofs" cpu >"$work/audit.log" 2>&1
python3 -Bu "$src/check.py" "$work/pair" "$p" "$work/proofs" "$out" "$work/audit.log" "$src/../../results/roomy"

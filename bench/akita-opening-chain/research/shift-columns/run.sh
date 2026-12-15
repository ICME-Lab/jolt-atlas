#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
a=$(cd "$1" && pwd)
data=$(cd "$2" && pwd)
mkdir -p "$3"
work=$(cd "$3" && pwd)
out=$4
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$work/target}"
export RAYON_NUM_THREADS=1 RUST_MIN_STACK=67108864 VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
(
    cd "$here"
    sed -e '/^cargo /,$d' -e 's@^here=.*@here=$(cd ../packed-trace \&\& pwd)@' ../packed-trace/run.sh |
      bash -s -- "$a" "$work/build"
)
bin=$work/build/src/bin
sed 's/policy.opening_basis_range = (3,3);/policy.opening_basis_range = (3,3); policy.inner_basis_range = (16,16);/' "$bin/traceplan.rs" > "$bin/shift16.rs"
cargo +1.99.1 build --manifest-path "$work/build/Cargo.toml" --bin shift16 --release --locked --jobs 2
exec "${PYTHON:-python3}" -Bu "$here/screen.py" "$data" "$CARGO_TARGET_DIR/release/shift16" "$out"

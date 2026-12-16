#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ref="$here/../sink-proof"
source <(sed -n '/^base=/,/^cp .*endpoints.inc/{ /^cp .*endpoints.inc/d; s/sink-proof/swiglu-proof/g; p; }' "$ref/build.sh")
sed -i.bak '/^fn catalog</i\
#[allow(dead_code)]
' "$dst/src/shared.inc"
cp "$here/../attention/endpoints.inc" "$here"/*.rs "$dst/src/"
sed -n '/^use akita_pcs::custom_source/,/^use std::time::Instant/p; /^fn el(/,/^}/p; /^fn inv(/,/^}/p; /^fn elapsed(/,/^}/p; /^fn scale(/,/^}/p; /^fn paired(/,/^}/p' "$ref/main.rs" > "$dst/src/paired.inc"
sed '/^fn range_claims(/,$d' "$here/../common-proof/ranges.rs" > "$dst/src/ranges.inc"
echo 'type Point=(Vec<E>,E);' >>"$dst/src/ranges.inc"
cd "$dst"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$dst/target}" RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864 VECLIB_MAXIMUM_THREADS=1
cargo +1.99.1 test --locked --jobs 2 --bin swiglu-proof
cargo +1.99.1 build --locked --jobs 2 --bin swiglu-proof --release

#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ref="$here/../sink-proof"
source <(sed -n '/^base=/,/^cp .*endpoints.inc/{ /^cp .*endpoints.inc/d; s/sink-proof/vocabulary-proof/g; p; }' "$ref/build.sh")
sed -i.bak 's/^    vars: usize,$/    vars: usize, width: usize,/; s/PolynomialGroupLayout::singleton(vars)/PolynomialGroupLayout::new(vars, width)/; s/1 << 23/1 << 28/;s/1 << 22/1 << 27/; s/{Field, One,/{One,/; s/{collections::BTreeSet, fs}/{fs}/' "$dst/src/shared.inc"
sed -n '/^use akita_pcs::custom_source/,/^use std::time::Instant/p; /^fn el(/,/^}/p; /^fn elapsed(/,/^}/p; /^fn scale(/,/^}/p' "$ref/main.rs" > "$dst/src/ops.inc"
sed '/^\/\/ I0201/,$d' "$here/../attention/endpoints.inc" >> "$dst/src/ops.inc"
sed '/^fn range_claims(/,$d' "$here/../common-proof/ranges.rs" >> "$dst/src/ops.inc"
cp "$here"/*.rs "$dst/src/"
cd "$dst"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$dst/target}" RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864
cargo +1.99.1 test --locked --jobs 2 --bin vocabulary-proof
cargo +1.99.1 build --locked --jobs 2 --bin vocabulary-proof --release

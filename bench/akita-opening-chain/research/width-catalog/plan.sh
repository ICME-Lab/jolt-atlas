#!/usr/bin/env bash
# I0578. Pin basis policies only during search. Admit under the original verifier.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=$(cd "$here/../.." && pwd)
akita=$(cd "$1" && pwd)
work=$2
out="$base/results/width-catalog"
mkdir -p "$work/src" "$out"
sed "s|path = \"akita/|path = \"$akita/|; /default-run/d; s/akita-fold-check/width-catalog/g" "$base/Cargo.toml" > "$work/Cargo.toml"
sed 's/akita-fold-check/width-catalog/g' "$base/Cargo.lock" > "$work/Cargo.lock"
{
    echo '#![allow(unused_imports)]'
    sed '/^fn measure</,$d; /^\/\//d' "$here/../causal/layouts.rs"
    cat "$here/plans.rs"
} > "$work/src/main.rs"
cd "$work"
export RAYON_NUM_THREADS=1 RUST_MIN_STACK=67108864
cargo +1.99.1 build --release --locked --offline -j 2
bin=${CARGO_TARGET_DIR:-$PWD/target}/release/width-catalog
"$bin" > prices.csv 2>profiles.csv
LC_ALL=C shasum -a 256 *.akita > roots.sha256
cp prices.csv profiles.csv roots.sha256 "$out"
wc -l "$out"/*csv "$out/roots.sha256"

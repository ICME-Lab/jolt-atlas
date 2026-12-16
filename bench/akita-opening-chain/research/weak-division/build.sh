#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=$(cd "$here/../.." && pwd)
akita=$(cd "$1" && pwd)
work=$2
mkdir -p "$work/src"
sed "s|path = \"akita/|path = \"$akita/|; /default-run/d; s/akita-fold-check/weak-division/g" "$base/Cargo.toml" > "$work/Cargo.toml"
sed 's/akita-fold-check/weak-division/g' "$base/Cargo.lock" > "$work/Cargo.lock"
{
  echo '#![allow(unused_imports)]'
  sed '/^fn measure</,$d; /^\/\//d' "$base/research/causal/layouts.rs"
  cat "$here/audit.rs"
} > "$work/src/main.rs"
export RAYON_NUM_THREADS=1 RUST_MIN_STACK=67108864
cargo +1.99.1 run --locked --jobs 2 --manifest-path "$work/Cargo.toml" -- "$3"/{23,24,25}-{virtual,activation}-{20,21}

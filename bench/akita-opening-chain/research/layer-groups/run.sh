#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=$(cd "$here/../.." && pwd)
a=$(cd "$1" && pwd)
work=$2
mkdir -p "$work/src/bin"
sed "s|path = \"akita/|path = \"$a/|; /default-run/d; s/^opt-level = 1/opt-level = 3/" "$base/Cargo.toml" >"$work/Cargo.toml"
cp "$base/Cargo.lock" "$work/"
{
    sed '/^fn measure</,$d; /use std::fs;/d; s/atlas_state_s16/atlas_roomy_w13/; /^\/\//d' "$here/../causal/layouts.rs"
    cat "$here/plan.inc"
} >"$work/src/bin/groups.rs"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$work/target}" RAYON_NUM_THREADS=1 RUST_MIN_STACK=67108864
cargo +1.99.1 build --manifest-path "$work/Cargo.toml" --bin groups --release --locked --jobs 2
exec python3 -B "$here/screen.py" "$CARGO_TARGET_DIR/release/groups" "$base/results/layer-groups"

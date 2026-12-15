#!/bin/bash
# I0226. Supply the pinned Akita and FlashProve directories and an empty work directory.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=$(cd "$here/../.." && pwd)
akita=$(cd "$1" && pwd)
work=$3
mkdir -p "$work/src/bin"
sed "s|path = \"akita/|path = \"$akita/|; /default-run/d; s/^opt-level = 1/opt-level = 3/" "$base/Cargo.toml" > "$work/Cargo.toml"
cp "$base/Cargo.lock" "$work/"
{
    sed '/^fn measure</,$d; s/{GroupedGenerationRequest, PrecommittedProducer}/GroupedGenerationRequest/; /use std::fs;/d; s/atlas_state_s16/atlas_roomy_w13/; /^\/\//d' "$here/../causal/layouts.rs"
    cat "$here/plan.inc"
} > "$work/src/bin/extent.rs"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$work/target}" RAYON_NUM_THREADS=1 RUST_MIN_STACK=33554432
cargo +1.99.1 build --manifest-path "$work/Cargo.toml" --bin extent --release --locked --jobs 2
python3 -B "$here/screen.py" "$2" "$CARGO_TARGET_DIR/release/extent" "$base/results"

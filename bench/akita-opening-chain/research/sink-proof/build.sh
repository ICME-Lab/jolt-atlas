#!/usr/bin/env bash
# Build the isolated experiment using the same field and PCS as qwen-fold.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=$(cd "$here/../.." && pwd)
akita=$(cd "$1" && pwd)
dst=$2
mkdir -p "$dst/src"
sed "s|path = \"akita/|path = \"$akita/|; /default-run/d; s/akita-fold-check/sink-proof/g; s/^opt-level = 1/opt-level = 3/" "$base/Cargo.toml" > "$dst/Cargo.toml"
sed 's/akita-fold-check/sink-proof/g' "$base/Cargo.lock" > "$dst/Cargo.lock"
sed -n '/^use akita_config/,/^const CHUNKS/{s/CpuBackend, DensePoly, GroupContext/CpuBackend, GroupContext/;s/collections::BTreeSet, //;p;}
/^#\[derive(Clone, Debug)\]/{N; /struct Signed/p;}
/^impl<const B: u32> CommitmentConfig/,/^}/p
/^fn catalog</,/^}/p
/^fn scalar(/,/^\/\/ The public model rows/{ /^\/\//d; p; }
/^fn fold(/,/^}/p
/^fn dot(/,/^}/p' "$base/research/qwen-fold/main.rs" > "$dst/src/shared.inc"
sed '/^pub(super) enum Column/,$d;s/{Field, One,/{One,/' "$base/src/segment/sumcheck.rs" > "$dst/src/round.rs"
sed -n '/^fn content_hash(/,/^}/p; /^fn write_frames(/,/^}/p; /^fn read_frames</,/^}/p' "$here/../attention/head.rs" >>"$dst/src/shared.inc"
# The standalone paired descent uses the single-pole reference only in tests.
awk '/^fn dot\(/ {print "#[cfg(test)]"} {print}' "$dst/src/shared.inc" > "$dst/shared.new"
mv "$dst/shared.new" "$dst/src/shared.inc"
awk '/^fn fraction_tree\(/ || /^    fn at\(.*;$/ {print "#[cfg(test)]"} {print}' "$here/../attention/fraction.inc" > "$dst/src/fraction.inc"
cp "$here/../attention/endpoints.inc" "$here"/{main,domain}.rs "$dst/src/"
cd "$dst"
export RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$dst/target}"
cargo +1.99.1 test --locked --jobs 2 --bin sink-proof
cargo +1.99.1 build --locked --jobs 2 --bin sink-proof --release
"$CARGO_TARGET_DIR/release/sink-proof" plan > pin
cat pin

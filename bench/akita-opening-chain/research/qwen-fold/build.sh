#!/bin/sh
# Build outside both the ONNX workspace and the unmodified Akita checkout.
set -eu
here=$(CDPATH= cd "$(dirname "$0")" && pwd)
base=$(CDPATH= cd "$here/../.." && pwd)
akita=$(CDPATH= cd "$1" && pwd)
dir=$2
mkdir "$dir"
mkdir "$dir/src"
sed "s|path = \"akita/|path = \"$akita/|" "$base/Cargo.toml" > "$dir/Cargo.toml"
cp "$base/Cargo.lock" "$dir/"
cp "$here"/main.rs "$here"/block.rs "$here"/response.rs "$here"/mlp.rs "$dir/src"
# Keep the existing equality, interpolation and protocol-channel implementation.
sed '/^pub(super) enum Column/,$d;s/{Field, One,/{One,/' "$base/src/segment/sumcheck.rs" > "$dir/src/round.rs"
cd "$dir"
CARGO_TARGET_DIR="$PWD/target" cargo +1.99.1 build --jobs 4 --locked --release
echo "$PWD/target/release/akita-fold-check"

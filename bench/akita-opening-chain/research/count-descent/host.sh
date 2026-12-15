#!/bin/sh
set -eu
cd "$(dirname "$0")"
out=$1
plain=$2
python3 -B prepare.py "$plain" "$out/host"
(cd "$out/host" && cargo +1.99.1 build --release --locked --bin akita-fold-check -j 2)
cp "${CARGO_TARGET_DIR:-$out/host/target}/release/akita-fold-check" "$out/reader"
mkdir -p "$out/device"
"$out/reader" forest prefix "$out/device"
python3 -B corpus.py "$out"

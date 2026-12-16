#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd "$(dirname "$0")" && pwd)
here="$source_dir/../swiglu-proof"
source <(sed '/^here=/d; /^cargo /,$d' "$here/build.sh")
cp "$source_dir/suffix.rs" src/
(cd src; python3 -B "$source_dir/install.py")
cargo +1.99.1 test --locked --jobs 2 --bin swiglu-proof
cargo +1.99.1 build --locked --jobs 2 --bin swiglu-proof --release
cp "$CARGO_TARGET_DIR/release/swiglu-proof" "$dst/compact"

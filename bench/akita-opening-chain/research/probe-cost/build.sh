#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
here="$src/../swiglu-proof"
source <(sed '/^here=/d; /^cargo /,$d' "$here/build.sh")
cp "$src"/{../constant-suffix/suffix,../quartet-proof/quartet,probe}.rs src/
(cd src; python3 -B "$src/../constant-suffix/install.py"; python3 -B "$src/../quartet-proof/install.py"; python3 -B "$src/install.py")
unset AKITA_QA AKITA_QUARTET PROBE_MODE
cargo +1.99.1 test --locked --jobs 2 --bin swiglu-proof
cargo +1.99.1 build --locked --jobs 2 --bin swiglu-proof --release
cp "$CARGO_TARGET_DIR/release/swiglu-proof" "$dst/author"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
version=b2a2506e0f3b4f86321106d253c4a8521c434e99
archive=8bd1b9fbb70dff2a50492a2f075a8e6786bc64bb3ad975bda9d21cf2c5c7a51a
mkdir -p build
if [ ! -f build/akita.tar.gz ]; then
    curl -fsSL "https://codeload.github.com/LayerZero-Labs/akita/tar.gz/$version" -o build/akita.tmp
    mv build/akita.tmp build/akita.tar.gz
fi
python3 - "$archive" <<'PY'
import hashlib, sys
with open("build/akita.tar.gz","rb") as f:
    if hashlib.file_digest(f,"sha256").hexdigest() != sys.argv[1]:
        raise SystemExit("Akita archive checksum mismatch")
PY
if [ ! -d build/akita ]; then
    tar -xzf build/akita.tar.gz -C build
    mv "build/akita-$version" build/akita
fi
cargo +1.99.1 build --locked --release "$@"

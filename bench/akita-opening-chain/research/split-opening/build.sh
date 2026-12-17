#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$2
prev=$here/../cuda-readout
mkdir -p "$work"
source <(sed '/^cd "\$dst"/,$d; s|cp "\$here"/\*.rs|cp "$here/../vocabulary-proof"/*.rs|' "$here/../vocabulary-proof/build.sh")
if [[ $3 == mac ]]; then
    python3 -B "$here/adapt.py" "$work" mac
    clang++ -std=c++20 -O3 -Wall -Werror -c "$here/native.cpp" -o "$work/native.o"
    cargo +1.99.1 rustc --manifest-path "$work/Cargo.toml" --release --locked --bin vocabulary-proof -j2 -- \
        -C opt-level=1 -C link-arg="$work/native.o"
    cp "$CARGO_TARGET_DIR/release/vocabulary-proof" "$work/readout"
else
    test "$3" = cuda
    cp "$prev/gpu.rs" "$work/src/"
    python3 -B "$prev/patch.py" "$work"
    python3 -B "$here/adapt.py" "$work" cuda
    SOURCE=../split-opening/split.cu sh "$here/../warp-grid/build.sh" "$work"
    source <(sed -n '/^sed -n .*zigcc/,$p' "$prev/build.sh")
fi

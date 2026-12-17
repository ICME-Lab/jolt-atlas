#!/bin/bash
# First prepare split-opening and width-catalog under the same work directory.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
prev=$here/../cuda-readout
work=$1
case $2 in mac|build) ;; *) exit 1 ;; esac
mkdir -p "$work"
cp -R "$work/../../split-opening/$2/"{src,Cargo.toml,Cargo.lock} "$work/"
python3 -B "$here/adapt.py" "$work" "$2"
if [[ $2 == mac ]]; then
    clang++ -O3 -std=c++20 -Wall -Werror -c "$here/digit.cpp" -o "$work/digit.o"
    cargo +1.99.1 rustc --manifest-path "$work/Cargo.toml" --release --locked --bin vocabulary-proof -j2 -- \
        -C opt-level=1 -C link-arg="$work/digit.o"
    cp "$CARGO_TARGET_DIR/release/vocabulary-proof" "$work/readout"
else
    SOURCE=../short-source/digit.cu sh "$here/../warp-grid/build.sh" "$work"
    source <(sed -n '/^sed -n .*zigcc/,$p' "$prev/build.sh")
fi

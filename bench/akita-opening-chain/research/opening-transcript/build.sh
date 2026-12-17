#!/bin/bash
set -euo pipefail
ours=$(cd "$(dirname "$0")" && pwd)
b=$3
mkdir -p "$b"
cp -R "$1/."  "$b/akita"
cp -R "$2/."  "$b/spongefish"
chmod -R u+w "$b/spongefish"
here=$ours/../split-opening
work=$b/build
mkdir -p "$work"
set -- "$b/akita" "$work" mac
source <(sed '1,/^here=/d' "$here/../vocabulary-proof/build.sh" | sed '/^cd "\$dst"/,$d; s|cp "\$here"/\*.rs|cp "$here/../vocabulary-proof"/*.rs|')
python3 -B "$here/adapt.py" "$work" mac
python3 -B "$ours/install.py" "$b"
clang++ -std=c++20 -O3 -Wall -Werror -c "$here/native.cpp" -o "$work/native.o"
cargo +1.99.1 rustc --manifest-path "$work/Cargo.toml" --release --offline --bin vocabulary-proof -j2 -- \
    -C opt-level=1 -C link-arg="$work/native.o"

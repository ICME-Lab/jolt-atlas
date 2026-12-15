#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=$(cd "$here/../.." && pwd)
a=$(cd "$1" && pwd)
mkdir -p "$2/src/bin"
w=$(cd "$2" && pwd)
sed "s|path = \"akita/|path = \"$a/|; /default-run/d; s/^opt-level = 1/opt-level = 3/" "$base/Cargo.toml" > "$w/Cargo.toml"
cp "$base/Cargo.lock" "$w/"
python3 -B "$here/source.py" "$w"
rustfmt +1.99.1 --edition 2021 "$w/src/bin/pool.rs"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$w/target}"
export RUST_MIN_STACK=67108864 RAYON_NUM_THREADS=2
ulimit -s 65520
opts=()
if [[ ${ZIG:-} ]];then
    sed -n '/^cat > .*zigcc.* <<.EOF./,/^chmod +x .*zigcc/p' "$here/../roomy-pair/linux.sh" > "$w/link.sh"
    work=$w
    source "$w/link.sh"
    export CC_x86_64_unknown_linux_gnu="$w/zigcc" AR_x86_64_unknown_linux_gnu=llvm-ar
    export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER="$w/zigcc"
    opts=(--target x86_64-unknown-linux-gnu)
fi
cargo +1.99.1 build --manifest-path "$w/Cargo.toml" --release --locked --bin pool "${opts[@]}" --jobs 2
if [[ ${ZIG:-} ]];then
    llvm-strip --strip-all -o "$w/pool" "$CARGO_TARGET_DIR/x86_64-unknown-linux-gnu/release/pool"
else
    cp "$CARGO_TARGET_DIR/release/pool" "$w/pool"
    (cd "$w" && ./pool plan && shasum -a 256 trace.akita)
fi

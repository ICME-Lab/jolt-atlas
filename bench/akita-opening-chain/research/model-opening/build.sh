#!/bin/bash
# Standalone registration, opening and verification using the pinned CPU backend.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=$(cd "$here/../.." && pwd)
akita=$(cd "$1" && pwd)
mkdir -p "$2/src/bin"
work=$(cd "$2" && pwd)
sed "s|path = \"akita/|path = \"$akita/|; /default-run/d; s/^opt-level = 1/opt-level = 3/" "$base/Cargo.toml" > "$work/Cargo.toml"
cp "$base/Cargo.lock" "$work/"
{
    sed '/^fn measure</,$d; /akita_planner/d; /akita_schedules::Validated/d; /use std::fs;/d; s/atlas_state_s16/atlas_roomy_w13/; s/{policy_of, /{/; s/CommittedGroupBatchProfile, //; s/, PolynomialGroupLayout//; /^\/\//d' "$here/../causal/layouts.rs"
    sed -n '/^fn coeff(/,/^\/\/ The public model rows/{ /^\/\/ The public model rows/!p; }' "$here/../qwen-fold/main.rs"
    sed -n '/^fn word(/,/^}/p' "$here/../single-root/control.rs"
    cat "$here/opening.rs"
} > "$work/src/bin/opening.rs"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$work/target}"
opts=()
bin="$CARGO_TARGET_DIR/release/opening"
if [[ ${ZIG:-} ]]; then
    sed -n '/^cat > .*zigcc.* <<.EOF./,/^chmod +x .*zigcc/p' "$here/../roomy-pair/linux.sh" > "$work/link.sh"
    source "$work/link.sh"
    export CC_x86_64_unknown_linux_gnu="$work/zigcc" AR_x86_64_unknown_linux_gnu=llvm-ar
    export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER="$work/zigcc"
    opts=(--target x86_64-unknown-linux-gnu)
    bin="$CARGO_TARGET_DIR/x86_64-unknown-linux-gnu/release/opening"
fi
cargo +1.99.1 build --manifest-path "$work/Cargo.toml" --release --locked --bin opening "${opts[@]}" -j 3
if [[ ${ZIG:-} ]]; then
    llvm-strip --strip-all -o "$work/opening" "$bin"
else
    cp "$bin" "$work/opening"
fi

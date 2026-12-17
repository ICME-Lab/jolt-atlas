#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$2
mkdir -p "$work"
# Rebuild the pinned host packet logic. Replace only author operations.
source <(sed '/^cd "\$dst"/,$d; s|cp "\$here"/\*.rs|cp "$here/../vocabulary-proof"/*.rs|' "$here/../vocabulary-proof/build.sh")
cp "$here/gpu.rs" "$work/src/"
python3 -B "$here/patch.py" "$work"
gpu=${AKITA_GPU:-"$here/../../../../cuda/qwen/build/akita-grouped"}
clang++ -O2 -std=c++17 -Wall -Werror -I"$gpu" "$here/host.cpp" -o "$work/test"
"$work/test"
SOURCE=../cuda-readout/bulk.cu sh "$here/../warp-grid/build.sh" "$work"
sed -n '/^cat > .*zigcc.* <<.EOF./,/^chmod +x .*zigcc/p' "$here/../roomy-pair/linux.sh" > "$work/link.sh"
source "$work/link.sh"
export CC_x86_64_unknown_linux_gnu="$work/zigcc" AR_x86_64_unknown_linux_gnu=llvm-ar
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER="$work/zigcc"
arch=x86_64-unknown-linux-gnu
cargo +1.99.1 build --manifest-path "$work/Cargo.toml" --release --locked --bin vocabulary-proof --target "$arch" -j2
llvm-strip --strip-all -o "$work/readout" "$CARGO_TARGET_DIR/$arch/release/vocabulary-proof"
file "$work/readout"
shasum -a 256 "$work/readout"

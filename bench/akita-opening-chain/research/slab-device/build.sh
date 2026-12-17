#!/bin/bash
# Reuse a finished I0567 CUDA build, I0572 instrumentation and I0573 CPU reference.
set -eu
workspace=$1
work="$workspace/slab-device"
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$work/build" "$work/tied"
cp "$workspace/split-opening/build/"{readout,grid.ptx} "$work/"
cp -R "$workspace/split-opening/build/src" "$work/build/"
cp "$workspace/product-slabs/build/"Cargo.* "$work/tied/"
cp -R "$workspace/product-slabs/build/src" "$work/tied/"
cp "$here/../cuda-readout/gpu.rs" "$work/tied/src/"
sed "s/'fn exact('/'const LOW:'/" "$here/../cuda-readout/patch.py" > "$work/patch.py"
python3 -B "$work/patch.py" "$work/tied"
python3 -B "$here/../split-opening/adapt.py" "$work/tied" cuda
python3 -B "$here/greedy.py" "$work"
sed -n '/^cat > .*zigcc.* <<.EOF./,/^chmod +x .*zigcc/p' "$here/../roomy-pair/linux.sh" > "$work/link.sh"
source "$work/link.sh"
export CC_x86_64_unknown_linux_gnu="$work/zigcc" AR_x86_64_unknown_linux_gnu=llvm-ar
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER="$work/zigcc"
arch=x86_64-unknown-linux-gnu
cargo +1.99.1 build --manifest-path "$work/tied/Cargo.toml" --release --offline --locked --bin slabs --target "$arch" -j2
llvm-strip --strip-all -o "$work/slabs" "$CARGO_TARGET_DIR/$arch/release/slabs"
bash "$here/profile.sh" "$workspace"

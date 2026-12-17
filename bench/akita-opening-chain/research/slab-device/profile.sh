#!/bin/bash
set -eu
work=$1/slab-device
here=$(cd "$(dirname "$0")" && pwd)
python3 -B "$here/profile.py" "$work"
export CC_x86_64_unknown_linux_gnu="$work/zigcc" AR_x86_64_unknown_linux_gnu=llvm-ar
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER="$work/zigcc"
arch=x86_64-unknown-linux-gnu
"$ZIG" cc -O2 -target x86_64-linux-gnu.2.31 -c "$here/blas.c" -o "$work/blas.o"
"$ZIG" c++ -O3 -target x86_64-linux-gnu.2.31 -c "$here/../split-opening/native.cpp" -o "$work/native.o"
for role in cpu meter;do
    args=()
    if test "$role" = cpu;then args=(-C "link-arg=$work/blas.o" -C "link-arg=$work/native.o"); fi
    cargo +1.99.1 rustc --release --offline --locked --manifest-path "$work/compare/$role/Cargo.toml" --bin vocabulary-proof --target "$arch" -j2 -- "${args[@]}"
    llvm-strip --strip-all -o "$work/$role" "$CARGO_TARGET_DIR/$arch/release/vocabulary-proof"
    file "$work/$role"
done
shasum -a 256 "$work/"{readout,grid.ptx,meter,slabs,cpu}

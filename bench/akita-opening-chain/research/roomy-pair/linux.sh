#!/bin/bash
# With the local proof audit finished, build the same request checker twice.
set -eu
work=$1
export PAIR_PIN="$(cat "$work/pin")" CARGO_TARGET_DIR="$work/target"
export CC_x86_64_unknown_linux_musl=clang AR_x86_64_unknown_linux_musl=llvm-ar
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER="$(rustc +1.99.1 --print sysroot)/lib/rustlib/aarch64-apple-darwin/bin/rust-lld"
export ZIG="${ZIG:-$work/zig/ziglang/zig}"
cat > "$work/zigcc" <<'EOF'
#!/bin/bash
set -eu
# Zig links its own unwinding implementation and chooses the linker.
args=()
for x in "$@";do
    case "$x" in -lgcc_s|-lgcc|-fuse-ld=*|-Wl,-Bdynamic|-nodefaultlibs) ;;
    *) args+=("$x");;
    esac
done
exec "$ZIG" cc -target x86_64-linux-gnu.2.31 "${args[@]}" -lunwind
EOF
chmod +x "$work/zigcc"
export CC_x86_64_unknown_linux_gnu="$work/zigcc" AR_x86_64_unknown_linux_gnu=llvm-ar
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER="$work/zigcc"
for abi in musl gnu;do
    arch=x86_64-unknown-linux-$abi
    cargo +1.99.1 build --manifest-path "$work/build/Cargo.toml" --release --locked --bin pair --target "$arch" -j 3
    llvm-strip --strip-debug -o "$work/pair-$abi" "$work/target/$arch/release/pair"
    file "$work/pair-$abi"
done

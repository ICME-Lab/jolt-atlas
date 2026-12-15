#!/bin/sh
set -eu
cd "$(dirname "$0")"
out=$1
plain=$2
mkdir -p "$out/host/src" "$out/device"
cp "$plain/Cargo.toml" "$plain/Cargo.lock" "$out/host/"
sed '/^fn fields/,$d' ../cuda-duplex/host.rs >"$out/host/src/main.rs"
cat host.inc >>"$out/host/src/main.rs"
(cd "$out/host" && cargo +1.99.1 build --release --locked --bin akita-fold-check -j 3)
cp "${CARGO_TARGET_DIR:-$out/host/target}/release/akita-fold-check" "$out/reader"
"$out/reader" prefix "$out/device/prefix.bin"
sh ../cuda-duplex/build.sh "$out/device"
SOURCE=../device-tags/device.cu sh ../warp-grid/build.sh "$out/device"
sed -e '/^def save/,$d' -e 's/buf(8),buf(256)/buf(8),buf(160000)/' ../cuda-duplex/driver.py >"$out/device/common.py"
cp driver.py cases.py "$out/device/"
(cd "$out/device" && COPYFILE_DISABLE=1 tar cf "$out/bundle.tar" prefix.bin grid.ptx cuda_api.py arithmetic.py common.py cases.py driver.py)

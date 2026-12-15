#!/bin/sh
# Build PTX before acquiring a CUDA device. Reuse the grouped Akita
# arithmetic and provide just the fixed-width type for headerless clang.
set -eu
cd "$(dirname "$0")"
gpu=${AKITA_GPU:-../../../../cuda/qwen/build/akita-grouped}
out=$1
mkdir -p "$out/headers"
test "$(shasum -a 256 "$gpu/fp64.cuh" | awk '{print $1}')" = 9d86af6fd2e5940d96dfbe534ba09cf572f25fc7f87e4bb88a3c583fdb46d24f
echo 'using uint64_t = unsigned long long;' >"$out/headers/cstdint"
${CXX:-clang++} --cuda-device-only -O3 -std=c++17 -x cuda --cuda-gpu-arch=sm_90 \
    -S -nocudalib -nocudainc -Wall -Werror -I"$out/headers" -I"$gpu" "${SOURCE:-grid.cu}" -o "$out/grid.ptx"
grep -E '^\.visible \.entry' "$out/grid.ptx"
shasum -a 256 "$out/grid.ptx"

#!/bin/sh
set -eu
cd "$(dirname "$0")"
out=$1
gpu=${AKITA_GPU:-../../../../cuda/qwen/build/akita-grouped}
test "$(shasum -a 256 "$gpu/duplex.cuh"|cut -d' ' -f1)" = 07c9a2264646346ed1600b8c2959545c8bfc081d489b24905818511da6c2db97
test "$(shasum -a 256 "$gpu/sumcheck.cuh"|cut -d' ' -f1)" = 1f8529f39dc232a9f7e3c193dde5a23fe33dafc41dcdadb2e7a8cc17ca8e78cf
mkdir -p "$out/headers"
cp ../cuda-leaves/intrinsics.h "$out/headers/cuda_runtime.h"
: >"$out/headers/cstddef"
python3 patch.py "$gpu/duplex.cuh" "$out/headers/duplex.cuh"
SOURCE=../cuda-duplex/work.cu sh ../warp-grid/build.sh "$out"
cp ../warp-grid/driver.py "$out/cuda_api.py"
cp ../warp-grid/arithmetic.py driver.py "$out/"

#!/bin/sh
# Reuse both of the previous short passes, the grouped Akita field
# and its production warp duplex. Build PTX before obtaining a GPU.
set -eu
cd "$(dirname "$0")"
out=$1
gpu=${AKITA_GPU:-../../../../cuda/qwen/build/akita-grouped}
test "$(shasum -a 256 "$gpu/duplex.cuh"|awk '{print $1}')" = 07c9a2264646346ed1600b8c2959545c8bfc081d489b24905818511da6c2db97
test "$(shasum -a 256 "$gpu/sumcheck.cuh"|awk '{print $1}')" = 1f8529f39dc232a9f7e3c193dde5a23fe33dafc41dcdadb2e7a8cc17ca8e78cf
mkdir -p "$out/headers"
cp intrinsics.h "$out/headers/cuda_runtime.h"
: >"$out/headers/cstddef"
SOURCE=../cuda-leaves/level.cu sh ../warp-grid/build.sh "$out"
cp ../warp-grid/driver.py "$out/cuda_api.py"
cp ../warp-grid/arithmetic.py driver.py "$out/"

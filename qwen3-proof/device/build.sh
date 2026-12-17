#!/usr/bin/env bash
# The host artifacts can be prepared on a machine without CUDA.
set -euo pipefail
cd "$(dirname "$0")/.."
case ${1:-} in
    host)
        mkdir -p build/plan
        export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"
        ./build.sh -p qwen3-proof --bin qwen3-proof
        ./build.sh -p qwen3-akita --example stack --message-format=json >build/stack.jsonl
        python3 device/prepare.py build/stack.jsonl build/plan
        "$CARGO_TARGET_DIR/release/examples/stack" setup build/plan 23 24 25 26 27 28 29 30
        ;;
    cuda)
        lib=build/sm_90/libakita_cuda.a
        make -C build/akita-cuda -j"${JOBS:-4}" CUDA_ARCH=sm_90 "$lib"
        nvcc -arch=sm_90 -std=c++17 -O3 --expt-relaxed-constexpr -Ibuild/akita-cuda \
            device/main.cu "build/akita-cuda/$lib" -lcublas -l:libcrypto.so.3 -o build/plan/author
        ;;
    *) echo "usage: $0 host|cuda" >&2; exit 2 ;;
esac

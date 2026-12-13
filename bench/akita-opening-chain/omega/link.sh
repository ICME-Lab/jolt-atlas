#!/usr/bin/env bash
# From the patched FlashProve root. Output directory contains obj/, setup/, gpu/.
set -eu -o pipefail
src=$(cd "$(dirname "$0")" && pwd)
out=$(cd "$1" && pwd)
target=$2
flags=(-O3 -fno-ipa-modref -std=c++17 -pthread -Iprover -Iblocks -I"$out/gpu" -DBLK_FIELD=2 -DDIGEST_WORDS=8)
o="$out/obj"
if [[ $target == verifier || $target == all ]]; then
  g++ "$src/bridge.cpp" -DBLK_COUNT_HASH_CALLS=1 "$o/verify.o" "$o/libomega_pcs.a" \
     "${flags[@]}" -l:libcrypto.so.3 -ldl -o "$out/verify_akita"
fi
if [[ $target == device || $target == all ]]; then
  g++ "$src/bridge.cpp" -DOMEGA_PROVER "${flags[@]}" -c -o "$o/bridge.o"
  objcopy --redefine-sym cudaMalloc=omega_malloc --redefine-sym cudaFree=omega_free \
      "$out/gpu/build/sm_90/libakita_cuda.a" "$o/akita.a"
  nvcc -O3 -std=c++17 -I"$out/gpu" -arch=sm_90 -cudart shared -c "$src/device.cu" -o "$o/device.o"
fi
if [[ $target == prover || $target == all ]]; then
  nvcc -std=c++17 -arch=sm_90a -cudart shared "$o/prove.o" "$o"/keeper{,2,3}.o \
    "$o"/{bridge.o,device.o,akita.a} -Xlinker -l:libcrypto.so.3 -lcublasLt -lcublas -lcuda -ldl -o "$out/prove_akita"
fi

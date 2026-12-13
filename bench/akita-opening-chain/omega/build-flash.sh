#!/usr/bin/env bash
# Run on the pinned, patched FlashProve tree. Save independent objects for later links.
set -euo pipefail
out=$(cd "$1" && pwd)
target=${2:-all}
nvcc_flags=(-O3 -std=c++17 -gencode=arch=compute_90a,code=sm_90a --extended-lambda --default-stream per-thread
 -I. -Xcompiler -fno-ipa-modref -DCCCL_DISABLE_NVTX -DDIGEST_WORDS=8 -DBLK_FIELD=2 -I../blocks
 -DSERVING_BUILD=1 -cudart shared)
src=$(cd "$(dirname "$0")" && pwd)
cd prover
if [[ $target != verifier ]]; then ./check_nvcc_version.sh; fi
if [[ $target == all || $target == verifier ]]; then
  date -u
  stamp=$(cd ../verifier/src && export LC_ALL=C && { sha256sum * ../../prover/*/plan_rounds.h ../../prover/hiding/token_plan.h; cd ../../blocks && find . -type f -name '*.h' ! -path '*/tests/*' | sort | xargs sha256sum; } | sha256sum | cut -c1-64)
  stamp=$({ printf '%s' "$stamp"; cd "$src" && sha256sum bridge.cpp verify.rs device.hpp; cd "$out" && sha256sum libomega_pcs.a; } | sha256sum | cut -c1-64)
  g++ -O2 -fno-ipa-modref -std=c++17 -pthread -I. -I../blocks -I../verifier/src -DBLK_FIELD=2 -DDIGEST_WORDS=8 -DBLK_COUNT_HASH_CALLS=1 \
    -DVF_SOURCE_DIGEST="\"$stamp\"" -c ../verifier/src/cp_verify.cpp -o "$out/verify.o"
fi
if [[ $target == all || $target == keeper ]]; then
  date -u
  nvcc "${nvcc_flags[@]}" -Xcompiler -msha,-msse4.1,-mssse3,-fno-gnu-unique -c hash_commitment/hf_keeper.cu -o "$out/keeper-all.o"
  # Preserve FlashProve's isolation of the keeper's private state.
  door=$(nm "$out/keeper-all.o" | awk '$2=="T" && $3~/^_ZN2hf14hf_keeper_unitE/ {print $3}')
  [[ $door =~ ^[A-Za-z0-9_]+$ ]]
  ld -r --force-group-allocation -o "$out/keeper-flat.o" "$out/keeper-all.o"
  objcopy --keep-global-symbol="$door" "$out/keeper-flat.o" "$out/keeper.o"
  for n in 2 3; do
    objcopy --redefine-sym "$door=${door/14hf_keeper_unit/16hf_keeper_unit_$n}" "$out/keeper.o" "$out/keeper$n.o"
  done
fi
if [[ $target == all || $target == prover ]]; then
  date -u
  nvcc "${nvcc_flags[@]}" -DCHAIN_HOST_ENGINE=1 -c prover/cp_prove.cu -o "$out/prove.o"
fi
date -u

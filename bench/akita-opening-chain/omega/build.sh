#!/usr/bin/env bash
# Local build. Run from bench/akita-opening-chain with a fresh output directory.
set -euo pipefail
f=$(cd "$1" && pwd)
mode=${3:-all}
[[ $mode == all || $mode == verifier ]]
mkdir "$2"
t=$(cd "$2" && pwd)
src="$PWD/omega"
rev=9e2bdd8ff5bf9c62f18263d7dac189b0400b260c
mkdir -p "$t"/{upstream,modified,builds,obj,source/gpu}
git -C "$f" archive "$rev" blocks prover verifier examples tools guide docs scales weight_sums \
    integrations/spool.py integrations/vllm/integer_model/{integer_model,LICENSE,NOTICE,licenses,OPERATING.md} | tar -xf - -C "$t/upstream"
cp -R "$t"/upstream/{blocks,prover,verifier} "$t/modified/"
(cd "$t/modified" && patch -p1 < "$src/flashprove.patch")
make -C ../../cuda/qwen prepare-akita
a=$(cd ../../cuda/qwen/build/akita-grouped && pwd)
bash omega/build-rust.sh "$a" "$t" "$mode"
if [[ $mode == verifier ]]; then
  mkdir "$t/gpu"
  cp "$a/fp64.cuh" "$t/gpu/"
else
  cp "$a"/*.cu "$a"/*.cuh "$a"/Makefile "$t/source/gpu/"
  (cd "$t/source" && sed '/^src = Path("pcs.cu")/,$d' "$src/../research/sampled-standard.py" | python3 -)
  mv "$t/source/stdgpu" "$t/gpu"
fi
image=nvidia/cuda:13.3.0-devel-ubuntu24.04
path=/usr/bin:/bin
if [[ $mode == all ]]; then path=/usr/local/cuda/bin:$path; fi
run_build() {
  docker run --rm -i --network none --platform linux/amd64 --user "$(id -u):$(id -g)" --entrypoint bash -e PATH="$path" \
    -v "$t:/out" -v "$src:/exp:ro" -w /out/modified "$image" "$@"
}
run_build -s "$mode" <<'IN'
set -euo pipefail
if [[ $1 == verifier ]]; then
    if command -v nvcc; then exit 1; fi
else
    make -C /out/gpu CUDA_ARCH=sm_90 build/sm_90/libakita_cuda.a -j2
fi
g++ -std=c++17 -O2 -ffunction-sections -Wl,--gc-sections -I/out/gpu -Iblocks -Iprover -DBLK_FIELD=2 -DDIGEST_WORDS=8 \
    /exp/field-check.cpp -l:libcrypto.so.3 -o /out/field-check
/out/field-check
if [[ $1 == all ]]; then
nvcc -O3 -std=c++17 -gencode=arch=compute_90a,code=sm_90a --extended-lambda --default-stream per-thread \
     -Xcompiler -fno-ipa-modref prover/compiler_sample.cu -o /out/compiler_sample
g++ -O2 -fno-ipa-modref -std=c++17 -ffp-contract=off -pthread -Wall -Wextra \
     -o /out/weight_sums /out/upstream/weight_sums/weight_sums.cpp
fi
cd "$(mktemp -d)"
cp -R /out/upstream/{blocks,prover,verifier} .
verifier/build.sh
cp bin/cp_verify /out/builds/
if [[ $1 == verifier ]]; then exit 0; fi
cd prover
for what in cp_commit cp_prove; do
    ./build.sh "serving_$what" 9e2bdd8ff5bf9c62f18263d7dac189b0400b260c
    cp build/hc/"$what" build/hc/"$what".build /out/builds/
done
IN
run_build /exp/build-flash.sh /out/obj "$mode"
run_build /exp/link.sh /out "$mode"
if [[ $mode == verifier ]]; then
  mkdir -p "$t/package"/{native,akita}
  cp "$t/builds/cp_verify" "$t/package/native/cp_verify"
  cp "$t/verify_akita" "$t/package/akita/cp_verify"
fi

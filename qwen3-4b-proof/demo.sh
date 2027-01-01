#!/usr/bin/env bash
set -euo pipefail
app=$(cd "$(dirname "$0")" && pwd)
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$app/target}"
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-3}"
reader="$CARGO_TARGET_DIR/release/reader"
reg="$app/demo/device.reg"
plan="$app/build/plan"

build_reader() {
    "$app/../qwen3-proof/build.sh" --manifest-path "$app/Cargo.toml" --bin reader --bin roots
}
case "${1:-check}" in
    build)
        build_reader
        ;;
    prepare)
        cd "$app"
        build_reader
        python3 ../qwen3-proof/device/prepare.py
        python3 stage.py
        cargo +1.99.1 build --locked --release --bin reader --message-format=json > build/reader.jsonl
        python3 prepare.py build/reader.jsonl "$plan"
        ;;
    checkpoint)
        cd "$app"
        rev=cdbee75f17c01a7cc42f958dc650907174af0554
        base="https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/resolve/$rev"
        mkdir -p work/checkpoint
        for file in tokenizer.json model-0000{1,2,3}-of-00003.safetensors; do
            path="work/checkpoint/$file"
            if [[ ! -f "$path" ]]; then
                curl -fL --retry 3 "$base/$file" -o "$path.part"
                mv "$path.part" "$path"
            fi
        done
        python3 register.py work/checkpoint work
        ;;
    check)
        build_reader
        cd "$app/demo"
        "$reader" check "$reg" history.json history.proof space.json space.proof \
            sum.json sum.proof sample.json sample.proof
        "$reader" check-pair "$reg" history.json history-pair.proof
        ;;
    cuda)
        arch="${CUDA_ARCH:-sm_90}"
        cuda_major=$(nvcc --version | sed -n 's/.*release \([0-9][0-9]*\)\..*/\1/p' | head -n1)
        if [[ -z "$cuda_major" || "$cuda_major" -lt 13 ]]; then
            echo "error: qwen3-4b-proof requires CUDA Toolkit 13.0 or newer (found $(nvcc --version | tail -n1))" >&2
            exit 1
        fi
        lib="build/$arch/libakita_cuda.a"
        make -C "$app/build/cuda" -j"${JOBS:-4}" CUDA_ARCH="$arch" "$lib"
        nvcc -arch="$arch" -std=c++17 -O3 --expt-relaxed-constexpr -I"$app/build/cuda" \
            "$app/device/main.cu" "$app/build/cuda/$lib" -lcublas -l:libcrypto.so.3 -o "$plan/author"
        ;;
    cuda-zk)
        arch="${CUDA_ARCH:-sm_90}"
        lib="build/$arch/libakita_cuda.a"
        make -C "$app/build/cuda" -j"${JOBS:-4}" CUDA_ARCH="$arch" "$lib"
        nvcc -arch="$arch" -std=c++17 -O3 --expt-relaxed-constexpr -I"$app/build/cuda" \
            "$app/device/zk_gpu.cu" "$app/build/cuda/$lib" -lcublas -l:libcrypto.so.3 -o "$plan/zk_gen"
        ;;
    cuda-zk-lib)
        arch="${CUDA_ARCH:-sm_120}"
        mkdir -p "$plan"
        nvcc -arch="$arch" -std=c++17 -O3 --expt-relaxed-constexpr -DQ4_ZK_SHARED \
            -shared -Xcompiler -fPIC -I"$app/build/cuda" \
            "$app/device/zk_gpu.cu" -lcublas -l:libcrypto.so.3 -o "$plan/libqwen3_zk_gpu.so"
        ;;
    zk-build)
        "$app/../qwen3-proof/build.sh" --manifest-path "$app/Cargo.toml" --bin zk_author --bin zk_plan
        ;;
    zk-test)
        cd "$app"
        cargo +1.99.1 test --release --lib zk -- --nocapture
        ;;
    prove|prove-pair)
        if (( $# != 4 )); then echo "demo.sh $1 WEIGHTS REQUEST OUTPUT" >&2; exit 2; fi
        work=$(mktemp -d)
        trap 'rm -f "$work/input.ids"; rmdir "$work"' EXIT
        shape=$("$reader" encode "$3" "$work/input.ids")
        read -r live resp keep <<< "$shape"
        mode=split
        verify=check
        if [[ $1 == prove-pair ]]; then mode=pair-split; verify=check-pair; fi
        weights=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
        output=$(cd "$(dirname "$4")" && pwd)/$(basename "$4")
        (cd "$plan"; ./author "$weights" "$reg" "$live" "$resp" "$keep" "$mode" "$work/input.ids" "$output")
        "$reader" "$verify" "$reg" "$3" "$output"
        ;;
    verify|verify-pair|report|report-pair)
        command=${1/verify/check}
        shift
        exec "$reader" "$command" "$reg" "$@"
        ;;
    *)
        echo "demo.sh check | build | prepare | checkpoint | cuda | prove[-pair] WEIGHTS REQUEST OUTPUT | verify[-pair] REQUEST PROOF | report[-pair] REQUEST PROOF" >&2
        exit 2
        ;;
esac

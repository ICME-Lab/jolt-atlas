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
    check)
        build_reader
        cd "$app/demo"
        "$reader" check "$reg" history.json history.proof space.json space.proof \
            sum.json sum.proof sample.json sample.proof
        "$reader" check-pair "$reg" history.json history-pair.proof
        ;;
    cuda)
        lib=build/sm_90/libakita_cuda.a
        make -C "$app/build/cuda" -j"${JOBS:-4}" CUDA_ARCH=sm_90 "$lib"
        nvcc -arch=sm_90 -std=c++17 -O3 --expt-relaxed-constexpr -I"$app/build/cuda" \
            "$app/device/main.cu" "$app/build/cuda/$lib" -lcublas -l:libcrypto.so.3 -o "$plan/author"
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
        echo "demo.sh check | build | cuda | prove[-pair] WEIGHTS REQUEST OUTPUT | verify[-pair] REQUEST PROOF | report[-pair] REQUEST PROOF" >&2
        exit 2
        ;;
esac

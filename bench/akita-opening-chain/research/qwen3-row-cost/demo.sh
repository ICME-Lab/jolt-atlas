#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
pin=230f4dcab02aade2c47d3e1c1ee207a33b20beba2b9504293439e0b59998109c
case ${1:-} in
    check)
        if [[ $# -eq 1 ]]; then
            unset CARGO_TARGET_DIR
            ./build.sh -p qwen3-proof --bin qwen3-proof >&2
            reader="$PWD/target/release/qwen3-proof"
        elif [[ $# -eq 2 ]]; then
            reader=$2
        else exit 2
        fi
        for profile in original vectors pair; do
            cmd=check-$profile
            if [[ $profile == original ]]; then cmd=check; fi
            "$reader" "$cmd" demo/device.reg "$pin" demo/request.json "demo/$profile.proof"
        done
        ;;
    cuda)
        [[ $# -eq 2 && -f $2/tiles.bin ]]
        model=$(cd "$2" && pwd -P)
        mkdir -p work
        mkdir work/new
        ./device/build.sh cuda
        cd build/plan
        for profile in original vectors pair; do
            mode=$profile-split
            if [[ $profile == original ]]; then mode=split; fi
            ./author "$model" ../../demo/device.reg "$pin" 1024 1001 1 "$mode" \
                ../../demo/request.ids "../../work/new/$profile.proof"
            cmp "../../demo/$profile.proof" "../../work/new/$profile.proof"
        done
        ;;
    *) echo "usage: ./demo.sh check [reader] | cuda MODEL_DIRECTORY" >&2; exit 2 ;;
esac

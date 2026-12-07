#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
arch=${CUDA_ARCH:-sm_100}
rust=${BITZ_RUST_TOOLCHAIN:-1.97.1}
make CUDA_ARCH="$arch"
cargo "+$rust" build --release --manifest-path oracle/Cargo.toml --target-dir oracle/target
bench="$PWD/build/$arch/gkr-bench"
oracle="$PWD/oracle/target/release/bitz-cuda-oracle"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT

case_run() {
    local t="$1" s="$2" pattern="$3" tail="$4" look="$5"
    "$oracle" prepare "$scratch/input" "$t" "$s" "$pattern"
    "$bench" "$t" "$s" 1 "$tail" 0 "$scratch/input" "$scratch/plain"
    if [[ "$pattern" == 0 ]]; then export BITZ_REQUIRE_LOOKAHEAD=1; fi
    BITZ_PREPACK=1 BITZ_CHECK_API=1 "$bench" "$t" "$s" 1 "$tail" "$look" "$scratch/input" "$scratch/ahead"
    unset BITZ_REQUIRE_LOOKAHEAD
    "$oracle" verify "$scratch/plain"
    "$oracle" verify "$scratch/ahead"
    cmp "$scratch/plain" "$scratch/ahead"
    BITZ_GKR_VARIANT=delayed-leaf "$bench" "$t" "$s" 1 "$tail" 0 "$scratch/input" "$scratch/delayed"
    cmp "$scratch/plain" "$scratch/delayed"
    if [[ "$s" == 7 ]]; then
        BITZ_GKR_VARIANT=paired-short-columns "$bench" "$t" "$s" 1 "$tail" 0 "$scratch/input" "$scratch/paired"
        cmp "$scratch/plain" "$scratch/paired"
    fi
}

case_run 11 12 0 1024 8192
case_run 13 7 1 64 4096
case_run 8 12 2 64 4096
case_run 12 9 3 256 4096

BITZ_ZERO_POINT=1 "$bench" 12 9 1 256 4096 "$scratch/input" "$scratch/zero"
"$oracle" verify "$scratch/zero"

python3 - "$oracle" "$scratch/ahead" "$scratch" <<'PY'
from pathlib import Path
import struct
import subprocess
import sys

oracle, proof, scratch = sys.argv[1:]
data = Path(proof).read_bytes()
t, s, _, _ = struct.unpack_from("<4I", data)
target = 16 + 16 * t * (2 * s + t + 1)
rows = target + 16 * (2 + s + t + s)
offsets = {"message": 16, "target": target, "handoff": target + 16,
           "row": rows, "column": rows + 16 * (1 << t)}
for name, offset in offsets.items():
    corrupted = bytearray(data)
    corrupted[offset] ^= 1
    path = Path(scratch, name)
    path.write_bytes(corrupted)
    result = subprocess.run([oracle, "verify", str(path)], capture_output=True)
    if result.returncode == 0:
        raise SystemExit(f"oracle accepted corrupted {name}")
PY

if [[ ${BITZ_SANITIZE:-0} == 1 ]]; then
    for tool in memcheck racecheck synccheck; do
        compute-sanitizer --tool "$tool" --error-exitcode 1 \
            "$bench" 12 9 1 256 4096 "$scratch/input" "$scratch/sanitized"
        "$oracle" verify "$scratch/sanitized"
    done
fi

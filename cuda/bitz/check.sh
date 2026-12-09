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

"$oracle" prepare-commitment-domain "$scratch/commit.domain"
for profile in 100 128; do
    for shape in "13 7 0" "16 7 3"; do
        read -r t s pattern <<< "$shape"
        "$bench" --commit "$t" "$s" "$profile" "$pattern" 2 "$scratch/commit.domain" "$scratch/commit"
        "$oracle" verify-commitment "$scratch/commit" "$t" "$s" "$pattern" "$profile"
    done
done

case_run() {
    local t="$1" s="$2" pattern="$3" tail="$4"
    "$oracle" prepare "$scratch/input" "$t" "$s" "$pattern"
    "$bench" "$t" "$s" 1 "$tail" "$scratch/input" "$scratch/plain"
    BITZ_PREPACK=1 BITZ_CHECK_API=1 "$bench" "$t" "$s" 1 "$tail" "$scratch/input" "$scratch/packed"
    "$oracle" verify "$scratch/plain"
    "$oracle" verify "$scratch/packed"
    cmp "$scratch/plain" "$scratch/packed"
}

case_run 11 12 0 1024
case_run 13 7 1 64
case_run 8 12 2 64
case_run 12 9 3 256

# A dense input exercises carries across limbs and a tiled column, including the
# upper fixed-base windows. Variable column sums exercise record order across tiles.
# A short empty column exercises the direct output.
for shape in "14 7 4" "14 7 0" "7 13 1"; do
    read -r t s pattern <<< "$shape"
    "$oracle" prepare-columns "$scratch/columns-input" "$t" "$s" "$pattern"
    BITZ_OPENING_COLUMNS=1 BITZ_CHECK_API=1 \
        "$bench" "$t" "$s" 1 1024 "$scratch/columns-input" "$scratch/columns-proof"
    "$oracle" verify-columns "$scratch/columns-proof"
done

# Different factor sizes exercise both sides of the BLAKE3 tree and the
# transition from row folds to column folds.
for shape in "8 12 0" "13 7 0"; do
    read -r t s pattern <<< "$shape"
    "$oracle" prepare-columns "$scratch/post-input" "$t" "$s" "$pattern"
    "$oracle" prepare-post-statement "$scratch/statement" "$t" "$s"
    BITZ_OPENING_COLUMNS=1 BITZ_POST_STATEMENT="$scratch/statement" BITZ_CHECK_API=1 \
        "$bench" "$t" "$s" 1 1024 "$scratch/post-input" "$scratch/post-proof"
    "$oracle" verify-post "$scratch/post-proof"
done

# Short columns exercise multiple claim reduction levels. Tall columns reuse
# the column contraction. The two profiles cover the presence and absence of OOD.
for shape in "8 17 0 100" "16 7 0 128"; do
    read -r t s pattern profile <<< "$shape"
    "$oracle" prepare-columns-compact "$scratch/ring-input" "$t" "$s" "$pattern"
    "$oracle" prepare-post-statement "$scratch/ring-post" "$t" "$s" "$profile"
    "$oracle" prepare-ring-statement "$scratch/ring-statement" "$t" "$s" "$pattern" "$profile"
    BITZ_OPENING_COLUMNS=1 BITZ_POST_STATEMENT="$scratch/ring-post" \
        BITZ_RING_STATEMENT="$scratch/ring-statement" BITZ_CHECK_API=1 \
        "$bench" "$t" "$s" 1 1024 "$scratch/ring-input" "$scratch/ring-proof"
    "$oracle" verify-ring "$scratch/ring-proof" "$scratch/ring-statement"
done

# Check the fold-only PoW opening and continuation against World/Flock using
# both GPU-generated and imported initial commitments.
for shape in "15 7 0 128" "13 7 0 128"; do
    read -r t s pattern profile <<< "$shape"
    "$oracle" prepare-columns-compact "$scratch/lig-input" "$t" "$s" "$pattern"
    "$oracle" prepare-post-statement "$scratch/lig-post" "$t" "$s" "$profile"
    "$oracle" prepare-ring-statement "$scratch/lig-ring" "$t" "$s" "$pattern" "$profile"
    prepare=prepare-ligerito
    if [[ $t == 15 ]]; then
        prepare=prepare-ligerito-config
    fi
    "$oracle" "$prepare" "$scratch/lig-commit" "$t" "$s" "$pattern" "$profile"
    BITZ_OPENING_COLUMNS=1 BITZ_POST_STATEMENT="$scratch/lig-post" \
        BITZ_RING_STATEMENT="$scratch/lig-ring" BITZ_LIGERITO_INPUT="$scratch/lig-commit" \
        BITZ_WARMUPS=0 BITZ_SKIP_BATCH=1 \
        "$bench" "$t" "$s" 1 1024 "$scratch/lig-input" "$scratch/lig-proof"
    "$oracle" verify-ring "$scratch/lig-proof" "$scratch/lig-ring"
    "$oracle" verify-ligerito "$scratch/lig-proof" "$scratch/lig-ring"
done

BITZ_ZERO_POINT=1 "$bench" 12 9 1 256 "$scratch/input" "$scratch/zero"
"$oracle" verify "$scratch/zero"

python3 - "$oracle" "$scratch/packed" "$scratch" <<'PY'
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
            "$bench" 12 9 1 256 "$scratch/input" "$scratch/sanitized"
        "$oracle" verify "$scratch/sanitized"
    done
fi

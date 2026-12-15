#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp="$3"
dest="$(cd "$here/../.." && pwd)/results/plateau-plans"
mkdir -p "$tmp" "$dest"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 RUST_MIN_STACK=67108864
"${CXX:-c++}" -Wall -Wextra -Werror -std=c++20 -O3 -fPIC -shared "$here/check.cpp" -o "$tmp/check.so"
"${PYTHON:-python3}" -Bu "$here/screen.py" "$1" "$2" "$tmp/check.so" "$dest" | tee "$dest/run.log"

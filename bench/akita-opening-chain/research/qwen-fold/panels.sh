#!/bin/bash
# One complete public packet, three optional regenerations from the registered Q10 tiles.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
exe=$1
seed=${2:-}
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
export RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864 AKITA_BASIS=shared
ulimit -s 65520
cd "$here/../../results/qwen3-fold"
shasum -a 256 -c panels.sha256
tar -xf panels.tar.xz -C "$root"
shasum -a 256 -c prefix.sha256
tar -xf prefix.tar.xz -C "$root"
for t in 54 216 1024 prefix; do
    cd "$root/p$t"
    export AKITA_PANELS=$t
    if [[ ! -e hints ]]; then
        [[ -n $seed ]] || continue
        mkdir trace
        cp model trace/
        options=(--panels "$t")
        case "$t" in
            216) cols=48 ;;
            1024) cols=198 ;;
            prefix)
                cols=270
                options=(--panels 1024 --prefix --mlx)
                cp mlx-tiles.sha256 trace/
                ;;
        esac
        ln -s "$seed"/w??.i16 trace/
        "${PYTHON:-python3}" "$here/trace.py" --stream trace request --six "${options[@]}" \
            2>trace.log | tail -c "+$((cols * 6291456 + 1))" >hints || { tail trace.log >&2; exit 1; }
        rm -r trace trace.log
    fi
    shasum -a 256 -c packet.sha256
    AKITA_CHECK_ORDER=1 "$exe" verify six request
    if [[ $t == 54 && ${AKITA_MUTATE:-0} == 1 ]]; then
        python3 "$here/check.py" "$exe" "$PWD" six
    elif [[ $t == prefix && ${AKITA_MUTATE:-0} == 1 ]]; then
        python3 "$here/test-prefix.py" "$exe" "$PWD"
    fi
done
# Reuse the already regenerated prefix bridges. No weight or auxiliary
# maxima file is needed in the covered verifier's directory.
if [[ -f "$root/pprefix/hints" ]]; then
    cd "$here/../../results/qwen3-fold"
    shasum -a 256 -c cover.sha256
    tar -xf cover.tar.xz -C "$root"
    cd "$root/pcert"
    for f in request registered; do cmp "$f" "../pprefix/$f"; done
    python3 - <<'PY'
from pathlib import Path
p = Path("../pprefix/hints")
owner = Path("../cover-assignment.bin").read_bytes()
assert len(owner) == 2002
n = p.stat().st_size - 4004
assert n > 0
with p.open("rb") as src, open("hints", "wb") as dst:
    while n:
        data = src.read(min(n, 1 << 20))
        assert data
        dst.write(data)
        n -= len(data)
    dst.write(owner)
PY
    shasum -a 256 -c ../cover.sha256
    export AKITA_PANELS=cover
    AKITA_CHECK_ORDER=1 "$exe" verify six request
    if [[ ${AKITA_MUTATE:-0} == 1 ]]; then
        python3 "$here/test-cover.py" "$exe" "$PWD"
    fi
fi

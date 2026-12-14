#!/bin/sh
# This needs only the earlier public model and hints, supplied by mlp.tar.xz.
set -eu
here=$(CDPATH= cd "$(dirname "$0")" && pwd)
exe=$1
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
export RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864 AKITA_BASIS=shared
ulimit -s 65520
cd "$here/../../results/qwen3-fold"
shasum -a 256 -c mlp.sha256
tar -xf mlp.tar.xz -C "$dir"
shasum -a 256 -c widths.sha256
tar -xf widths.tar.xz -C "$dir"
cd "$dir"
for v in 4 5 6 tail5 tail6; do
  export AKITA_OPENING=$v
  for name in jp en left right; do
    d="$dir/$v/$name"
    case "$name" in
      jp|en) lang=$name; files="registered joint.akita"; set -- six ;;
      left) lang=jp; files="registered bundle.akita bits opening"; set -- duo 0 ;;
      right) lang=en; files="registered bundle.akita bits opening"; set -- duo 1 ;;
    esac
    for f in $files; do cp "$v/$f" "$d/"; done
    for f in request model hints; do cp "mlp-$lang/$f" "$d/"; done
    echo "$v $name"
    (cd "$d" && AKITA_CHECK_ORDER=1 "$exe" verify "$1" request ${2:+"$2"})
    for other in 3 4 5 6 tail5 tail6; do
      if [ "$other" = "$v" ]; then continue; fi
      if (cd "$d" && AKITA_OPENING=$other "$exe" verify "$1" request ${2:+"$2"}) 2>"$dir/error"; then exit 1; fi
      grep -Eq 'wrong (pair|model) registration' "$dir/error" || exit 1
    done
    if [ "${AKITA_MUTATE:-0}" = 1 ]; then
      python3 "$here/check.py" "$exe" "$d" "$@"
    fi
  done
done

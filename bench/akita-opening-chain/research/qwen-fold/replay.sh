#!/bin/sh
# The scratch directory contains verifier material only.
set -eu
export RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864
ulimit -s 65520
here=$(CDPATH= cd "$(dirname "$0")" && pwd)
exe=$(CDPATH= cd "$(dirname "$1")" && pwd)/$(basename "$1")
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cd "$here/../../results/qwen3-fold"
shasum -a 256 -c packets.sha256
tar -xf packets.tar.xz -C "$dir"
for mode in public packed block repeated readme distinct; do
  kind=block
  if [ "$mode" = public ] || [ "$mode" = packed ]; then kind=$mode; fi
  echo "$mode"
  (cd "$dir/$mode" && "$exe" verify "$kind")
done
for mode in response japanese single1 single2 single3 single4; do
  echo "$mode"
  (cd "$dir/$mode" && "$exe" verify response request)
done
python3 "$here/check.py" "$exe" "$dir/response"
python3 "$here/check.py" "$exe" "$dir/japanese"
shasum -a 256 -c chats.sha256
tar -xf chats.tar.xz -C "$dir"
for mode in chatjp chaten; do
  echo "$mode"
  python3 "$here/check.py" "$exe" "$dir/$mode"
done
shasum -a 256 -c mlp.sha256
tar -xf mlp.tar.xz -C "$dir"
for mode in mlp-jp mlp-en; do
  echo "$mode"
  python3 "$here/check.py" "$exe" "$dir/$mode"
done
# Same input, registration, hints and commitments. Only these two files differ.
shasum -a 256 -c rows.sha256
for n in jp en; do cp -R "$dir/mlp-$n" "$dir/rows-$n"; done
tar -xf rows.tar.xz -C "$dir"
for mode in rows-jp rows-en; do
  echo "$mode"
  python3 "$here/check.py" "$exe" "$dir/$mode" rows
done
# Same model, schedule, public request and hints. The aligned layout
# has its own weight registration and fresh digit commitments.
shasum -a 256 -c aligned.sha256
for n in jp en; do cp -R "$dir/mlp-$n" "$dir/aligned-$n"; done
tar -xf aligned.tar.xz -C "$dir"
for mode in aligned-jp aligned-en; do
  echo "$mode"
  python3 "$here/check.py" "$exe" "$dir/$mode" aligned
done

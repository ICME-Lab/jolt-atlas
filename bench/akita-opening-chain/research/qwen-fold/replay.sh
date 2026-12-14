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

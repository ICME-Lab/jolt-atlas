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
# Separate local verifier inputs. Neither side needs the other request,
# hints, reduction or branch. The catalog, bits and opening occur once.
shasum -a 256 -c pair.sha256
tar -xf pair.tar.xz -C "$dir"
for n in jp en; do
  slot=0
  if [ "$n" = en ]; then slot=1; fi
  for f in request hints model registered; do cp "$dir/aligned-$n/$f" "$dir/pair-$n/"; done
  for f in pair.akita bits opening; do cp "$dir/pair-common/$f" "$dir/pair-$n/"; done
  echo "pair-$n"
  python3 "$here/check.py" "$exe" "$dir/pair-$n" pair "$slot"
done
# Equal-point grouped commitments. Only the model, public input and
# intermediate hints are shared with the earlier per-column archive.
shasum -a 256 -c columns.sha256
tar -xf columns.tar.xz -C "$dir"
for n in jp en; do
  for f in request hints model; do cp "$dir/mlp-$n/$f" "$dir/columns-$n/"; done
  echo "columns-$n"
  (cd "$dir/columns-$n" && AKITA_CHECK_ORDER=1 "$exe" verify columns request)
  python3 "$here/check.py" "$exe" "$dir/columns-$n" columns
done
# Only three commitments. Each verifier sees one local transcript and
# one sibling branch. Shared material is stored once in the archive.
shasum -a 256 -c bundle.sha256
tar -xf bundle.tar.xz -C "$dir"
for n in jp en; do
  slot=0
  if [ "$n" = en ]; then slot=1; fi
  for f in request hints model registered; do cp "$dir/columns-$n/$f" "$dir/bundle-$n/"; done
  for f in bundle.akita bits opening; do cp "$dir/bundle-common/$f" "$dir/bundle-$n/"; done
  echo "bundle-$n"
  python3 "$here/check.py" "$exe" "$dir/bundle-$n" bundle "$slot"
done
# Dense low limbs, quaternary high limbs inside each gate table.
shasum -a 256 -c six.sha256
tar -xf six.tar.xz -C "$dir"
for n in jp en; do
  slot=0
  if [ "$n" = en ]; then slot=1; fi
  for f in request hints model registered; do
    cp "$dir/columns-$n/$f" "$dir/six-$n/"
    cp "$dir/columns-$n/$f" "$dir/duo-$n/"
  done
  cp "$dir/six-common/joint.akita" "$dir/six-$n/"
  for f in bundle.akita bits opening; do cp "$dir/duo-common/$f" "$dir/duo-$n/"; done
  echo "six-$n"
  (cd "$dir/six-$n" && AKITA_CHECK_ORDER=1 "$exe" verify six request)
  python3 "$here/check.py" "$exe" "$dir/six-$n" six
  echo "duo-$n"
  python3 "$here/check.py" "$exe" "$dir/duo-$n" duo "$slot"
done

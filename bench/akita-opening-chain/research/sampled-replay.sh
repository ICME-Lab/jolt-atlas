#!/bin/sh
# From bench/akita-opening-chain, pass a FlashProve checkout and a new scratch directory.
# The upstream Rust dependencies must already be cached. No GPU or secret files.
set -eu
root=$(pwd)
flash=$(cd "$1" && pwd)
mkdir "$2"
work=$(cd "$2" && pwd)
make -C ../../cuda/qwen prepare-akita
a=$(cd ../../cuda/qwen/build/akita-grouped && pwd)
up=$a/reference/upstream
catalog=$up/artifacts/schedules/fp64_dense.aks
c++ -O3 -std=c++17 -DBLK_FIELD=2 -I"$flash/blocks" -I"$a" research/sampled-link.cpp -o "$work/link"
c++ -O3 -std=c++17 -DSAMPLE_PACKED -I"$a" research/sampled-data.cpp -o "$work/check"
mkdir "$work/data" "$work/archive"
tar -xJf results/sampled-single.tar.xz -C "$work/archive"
single=$root/research/sampled-single.py
(cd "$work/data" && ../check model)
(cd "$work/archive" && python3 "$single" bootstrap "$work/data")
# Recompute the folded g from the upstream full-size proof. This also tests
# the actual mask coefficients and five stages using a direct column oracle.
mkdir "$work/example" "$work/data/public"
bash research/sampled-published.sh "$flash" "$work/example" > "$work/published.log" 2>&1
grep -E '^(published |sizing |YES|result-v1)' "$work/published.log"
grep -q '^YES$' "$work/published.log"
sh research/sampled-actual.sh "$flash" "$work/example"
(cd "$work/data/public" && python3 "$root/research/sampled-final.py" stage "$work/example")
cmp "$work/data/cycles" "$work/data/public/cycles"
sh research/sampled-setup.sh "$a" "$work" standard
SAMPLED_N=29 sh research/sampled-root.sh "$up" "$work"
cd "$work/archive"
for b in 1 24; do
    for f in indices trusted; do cmp "b$b/$f" "../data/c29b$b/$f"; done
done
echo "Both public anchors independently recomputed"
set -- "$work/link" "$work/check" "$work/fixture-std" "$catalog"
python3 "$single" verify "$@" > "$work/members"
diff -u "$root/results/sampled-single.log" "$work/members"
cat "$work/members"
# Give the last verifier only client 7 and public inputs, in a clean directory.
mkdir -p "$work/one/b24"
cp model-id "$work/one"
cp b24/client7.bin b24/indices b24/trusted "$work/one/b24"
cd "$work/one"
python3 "$single" verify "$@" 24 7
echo "Single packet replay matched without siblings"

cd "$work/data/public"
python3 "$root/research/sampled-final.py" verify "$work/example" "$root/results/sampled-final.bin" "$work/fixture-std" "$catalog" > "$work/joined.log"
tail -1 "$root/results/sampled-final-verified.log" > "$work/expected"
tail -1 "$work/joined.log" > "$work/observed"
diff -u "$work/expected" "$work/observed"
cat "$work/joined.log"

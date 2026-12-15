#!/bin/sh
set -eu
here=$(cd "$(dirname "$0")" && pwd)
source_dir=$1
dest=$2
cv=$3
export RUST_MIN_STACK=67108864 RAYON_NUM_THREADS=4
ulimit -s 65520
for side in check gpu; do
  dir=$dest/$side
  python3 -B "${4:-$here/prepare.py}" "$source_dir/$side" "$dir"
  (
    cd "$dir"
    if [ "$side" = check ]; then
      export CARGO_TARGET_DIR=$cv/plain/target
      cargo +1.99.1 build --locked --features audit -j 3 --release --bin akita-fold-check
    else
      export CARGO_TARGET_DIR=$cv/gpu/target
      cargo +1.99.1 rustc --locked --features metal -j 3 --release --bin akita-fold-check -- -L "native=$cv/gpu" -l static=resident -l framework=Foundation -l framework=Metal -l dylib=c++ -l dylib=objc
    fi
    cp "$CARGO_TARGET_DIR/release/akita-fold-check" run
  )
done

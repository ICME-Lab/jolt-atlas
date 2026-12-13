#!/bin/sh
# Run from the benchmark directory with the grouped CUDA source and a temporary build directory.
set -eu
a=$(cd "$1" && pwd)
up="$a/reference/upstream"
work=$(cd "$2" && pwd)
mkdir -p "$work/rust/src/bin"
cp "$a/opening-layout.rs" "$work/rust/src/bin/layout.rs"
cp research/sampled-fixture.rs "$work/rust/src/bin/fixture.rs"
cp Cargo.lock "$work/rust"
sed "s#akita/crates/#$up/crates/#g; /default-run/d" Cargo.toml > "$work/rust/Cargo.toml"
cd "$work/rust"
cargo +1.99.1 build --locked --offline --jobs 2 --release --features akita-pcs/cuda-sumcheck-no-pow --bin fixture --bin layout
for n in 28 29 30; do
    case_dir="$work/data/dense$n"
    target/release/fixture "$up/artifacts/schedules/fp64_dense.aks" "$case_dir" "$n" export
    target/release/layout "$up" "$case_dir/layout-0" "$n" matched-dense
done

#!/usr/bin/env bash
# From bench/akita-opening-chain. The exported prover setup is never read by the verifier.
set -euo pipefail
a=$(cd "$1" && pwd)
out=$(cd "$2" && pwd)
r=$out/rust
mkdir -p "$r/src/bin" "$out/setup" "$out/obj"
cp "$a/opening-layout.rs" "$r/src/bin/layout.rs"
cp research/sampled-fixture.rs "$r/src/bin/fixture.rs"
cp "$a/reference/upstream/artifacts/schedules/fp64_dense.aks" "$r/src/"
cp omega/verify.rs "$r/src/lib.rs"
cp Cargo.lock "$r"
sed "s#akita/crates/#$a/reference/upstream/crates/#g; /default-run/d" Cargo.toml >"$r/Cargo.toml"
printf '\n[lib]\nname="omega_pcs"\ncrate-type=["staticlib"]\n' >>"$r/Cargo.toml"
cd "$r"
export CARGO_TARGET_DIR="$r/target"
flags=(+1.99.1 build --locked --offline -j 2 --release)
if [[ ${3:-all} == all ]]; then
  cargo "${flags[@]}" --bin layout --bin fixture
  for n in 26 28 29; do
    dir="$out/setup/$n"
    target/release/fixture src/fp64_dense.aks "$dir" "$n" export
    target/release/layout "$a/reference/upstream" "$dir/layout-0" "$n" matched-dense
  done
fi
if [[ $(uname) == Darwin ]]; then
    export CC_x86_64_unknown_linux_gnu=clang AR_x86_64_unknown_linux_gnu=llvm-ar
fi
cargo "${flags[@]}" --target x86_64-unknown-linux-gnu --lib
cp target/x86_64-unknown-linux-gnu/release/libomega_pcs.a "$out/obj/"

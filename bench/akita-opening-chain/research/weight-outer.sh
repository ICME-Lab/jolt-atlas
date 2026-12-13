#!/bin/sh
# Add a test to a disposable copy. Do not alter the reference checkout.
set -eu
home=$(cd "$(dirname "$0")" && pwd)
cd "${1:?give the Akita checkout}"
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
cp -R crates artifacts Cargo.lock Cargo.toml rust-toolchain.toml "$temp"
cd "$temp"
cat "$home/weight-outer.rs" >> crates/akita-cpu-backend/src/commitment/tests/api.rs
cargo test --offline --locked --jobs 2 -p akita-cpu-backend --lib sampled_weight_outer_identity -- --nocapture > output
grep '^Checked fp64_dense' output
grep 'test result: ok. 1 passed' output >/dev/null

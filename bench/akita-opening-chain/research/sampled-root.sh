#!/bin/sh
# $1 checkout, $2 disposable build directory with the local reference data in data/
set -eu
here=$(cd "$(dirname "$0")" && pwd)
work=$(cd "$2" && pwd)
export SAMPLED_MODEL="$work/data"
mkdir -p "$work/authority"
cd "$1"
cp -R crates artifacts Cargo.lock Cargo.toml rust-toolchain.toml "$work/authority/"
cd "$work/authority"
cat "$here/sampled-root.rs" >> crates/akita-cpu-backend/src/commitment/tests/api.rs
RAYON_NUM_THREADS=4 cargo test --offline --locked --jobs 3 --release -p akita-cpu-backend --lib sampled_model_authority -- --nocapture

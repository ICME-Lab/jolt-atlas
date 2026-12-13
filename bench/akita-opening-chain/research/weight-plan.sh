#!/bin/sh
# Use a local Akita checkout. Only validate schedules, never construct proofs.
set -eu
home=$(cd "$(dirname "$0")" && pwd)
cd "${1:?give the Akita checkout}"
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
mkdir "$temp/src"
cp "$home/${2:-weight-plan}.rs" "$temp/src/main.rs"
cp Cargo.lock "$temp/Cargo.lock"
cat > "$temp/Cargo.toml" <<END
[package]
name = "weight-plan"
version = "0.0.0"
edition = "2021"
[dependencies]
akita-config = { path = "$PWD/crates/akita-config" }
akita-planner = { path = "$PWD/crates/akita-planner" }
akita-params = { path = "$PWD/crates/akita-params" }
akita-schedules = { path = "$PWD/crates/akita-schedules" }
[workspace]
END
cargo run --offline --release --quiet --jobs 3 --manifest-path "$temp/Cargo.toml"

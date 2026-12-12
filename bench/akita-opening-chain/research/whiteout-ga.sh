#!/usr/bin/env bash
# Run inside a temporary copy of Jolt. The caller supplies a local Git
# checkout containing the preview commit and a synthetic --matrices dump.
set -euo pipefail
pin=35c31989664a6c799c0ee1b88ad4878f8647d7a3
here=$(cd "$(dirname "$0")" && pwd)
export GA_DIR=$(cd "${2:?supply the synthetic --matrices directory}" && pwd)
test -s "$GA_DIR/ga0.bin" && test -s "$GA_DIR/ga1.bin" || exit 1
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
git -C "${1:?supply the Jolt checkout}" archive "$pin" | tar -xf - -C "$work"
cd "$work"
dst=crates/jolt-akita/src/whiteout
cp "$here/whiteout-ga.rs" "$dst/atlas_ga.rs"
printf '\n#[path="atlas_ga.rs"] mod atlas_ga;\n' >> "$dst/tests.rs"
cargo +1.99.1 test --locked -p jolt-akita --features zk-prover --lib -- \
  --test-threads=1 --nocapture atlas_ga_masked whiteout_opening_verifies_and_rejects_a_flipped_response_byte

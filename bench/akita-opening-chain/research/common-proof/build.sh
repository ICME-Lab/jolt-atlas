#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ref="$here/../sink-proof"
# Assemble the identical native field, weighted sumcheck and signed PCS codec.
source <(sed -n '/^base=/,/^cp .*endpoints.inc/{ /^cp .*endpoints.inc/d; s/sink-proof/common-proof/g; p; }' "$ref/build.sh")
sed -i.bak '/^fn catalog</i\
#[allow(dead_code)]
' "$dst/src/shared.inc"
cp "$here/../attention/endpoints.inc" "$here"/*.rs "$dst/src/"
sed -n '/^use akita_pcs::custom_source/,/^type Point/p; /^fn el(/,/^}/p; /^fn inv(/,/^}/p; /^fn as_u32(/,/^}/p; /^fn elapsed(/,/^}/p; /^fn start(/,/^}/p; /^fn pairs(/,/^}/p; /^fn position(/,/^}/p; /^fn scale(/,/^}/p; /^fn limbs(/,/^}/p; /^fn packed(/,/^}/p; /^fn paired(/,/^}/p' "$ref/main.rs" |
sed '/^const TAG:/d; /^const SIDE:/d' > "$dst/src/paired.inc"
# Every head now projects the same physical V with its own output weights.
sed -e 's/d\.u + d\.a\[h \* T + i\]/d.u[h*T+i] + d.a[h*T+i]/' \
    -e 's/d\.u + d\.a\[h \* T + j\]/d.u[h*T+j] + d.a[h*T+j]/' \
    -e 's/d\.u \* mass/d.u[v] * mass/' \
    -e 's/d\.v\[h \/ 2 \* T + j\]/d.v[h*T+j]/g' \
    -e 's/d\.v\[j - 96\]/d.v[h*T+i-96]/g; s/d\.v\[j\]/d.v[h*T+i]/g' \
    "$ref/domain.rs" > "$dst/src/domain.inc"
cd "$dst"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$dst/target}" RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864
cargo +1.99.1 test --locked --jobs 2 --bin common-proof
cargo +1.99.1 build --locked --jobs 2 --bin common-proof --release

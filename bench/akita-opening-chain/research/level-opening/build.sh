#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=$(cd "$here/../.." && pwd)
akita=$(cd "$1" && pwd)
dst=$2
mkdir -p "$dst/src"
sed "s|path = \"akita/|path = \"$akita/|; /default-run/d; s/akita-fold-check/level-opening/g; s/^opt-level = 1/opt-level = 3/" "$base/Cargo.toml" > "$dst/Cargo.toml"
sed 's/akita-fold-check/level-opening/g' "$base/Cargo.lock" > "$dst/Cargo.lock"
{
    sed -n '/^use akita_config/,/^type E =/p; /^fn scalar(/,/^}/p; /^fn ext(/,/^}/p; /^fn site(/,/^}/p; /^fn digest(/,/^}/p; /^fn coeff(/,/^}/p; /^fn parse(/,/^}/p' "$here/../qwen-fold/main.rs"
    sed -n '/^type Result</,/^impl<const/p; /^    type Field =/,/^}/p' "$here/../causal/layouts.rs"
    sed -n '/^fn raw(/,/^}/p' "$here/../attention/head.rs"
    sed -n '/^fn el(/,/^}/p; /^fn inv(/,/^}/p; /^fn elapsed(/,/^}/p' "$here/../sink-proof/main.rs"
    sed -n '/^pub(super) fn equality(/,/^}/p' "$base/src/segment/sumcheck.rs" | sed 's/pub(super) //'
    awk '{print} /^fn joined\(/{stop=1} stop && /^}/{exit}' "$here/../split-contraction/partials.rs"
} > "$dst/src/shared.inc"
cp "$here/main.rs" "$dst/src/"
cd "$dst"
export RUST_MIN_STACK=67108864 CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$dst/target}"
cargo +1.99.1 build --locked --release --jobs 2

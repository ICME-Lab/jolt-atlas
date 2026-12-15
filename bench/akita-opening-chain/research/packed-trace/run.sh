#!/bin/bash
# Feed the same source and planner as the physical model screen with different bounds.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=$(cd "$here/../.." && pwd)
a=$(cd "$1" && pwd)
work=$2
mkdir -p "$work/src/bin"
sed "s|path = \"akita/|path = \"$a/|; /default-run/d; s/^opt-level = 1/opt-level = 3/" "$base/Cargo.toml" > "$work/Cargo.toml"
cp "$base/Cargo.lock" "$work/"
{
    sed '/^fn measure</,$d; /use std::fs;/d; /^\/\//d; /fn schedule_family_name/,/^    }/d; /^    fn committed_source_class/,$d' "$here/../causal/layouts.rs"
    cat <<'RUST'
    fn committed_source_class() -> CommittedSourceClass { CommittedSourceClass::BalancedSignedDigit }
    fn schedule_family_name() -> &'static str { "atlas_trace_pool" }
}
RUST
    sed '/^type C =/d; s/^fn measure(/fn measure<C: CommitmentConfig>(/; /^fn main(/,$d' "$here/../layer-groups/plan.inc"
    cat <<'RUST'
fn main() -> Result<()> {
    let a=std::env::args().skip(1).map(|v|v.parse::<usize>().unwrap()).collect::<Vec<_>>();
    let [b,n,m]=a[..] else {unreachable!()};
    macro_rules! candidates{($($t:literal),*)=>{match b {
        $($t=>measure::<Signed<$t>>("trace",n,m,vec![]),)*
        _=>panic!()
    }}}
    candidates!(8,9,10,11,12,13,14,15,16)?;
    Ok(())
}
RUST
} >"$work/src/bin/traceplan.rs"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$work/target}" RAYON_NUM_THREADS=1 RUST_MIN_STACK=67108864
cargo +1.99.1 build --manifest-path "$work/Cargo.toml" --bin traceplan --release --locked --jobs 2
exec python3 -Bu "$here/price.py" "$CARGO_TARGET_DIR/release/traceplan" "$base/results/packed-trace"

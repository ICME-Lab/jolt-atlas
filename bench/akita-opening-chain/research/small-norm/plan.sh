#!/usr/bin/env bash
# Pure signed roots only. Read back each catalog through the validated API.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=$(cd "$here/../.." && pwd)
akita=$(cd "$1" && pwd)
work=$2
out="$base/results/small-norm"
mkdir -p "$work/src" "$out"
sed "s|path = \"akita/|path = \"$akita/|; /default-run/d; s/akita-fold-check/norm-layout/g" "$base/Cargo.toml" > "$work/Cargo.toml"
sed 's/akita-fold-check/norm-layout/g' "$base/Cargo.lock" > "$work/Cargo.lock"
{
    echo '#![allow(unused_imports)]'
    sed '/^fn plans(/,$d; /^\/\//d' "$here/../causal/layouts.rs"
    sed 's/^fn main()/fn audit()/;s|{dir}/pair.akita|{dir}.akita|' "$here/../weak-division/audit.rs"
    cat <<'RS'
fn main() -> Result<()> {
    if std::env::args().nth(1).as_deref() == Some("plan") {
        println!("case,n,width,groups,recursions,root,total,setup,payload");
        for n in [16,18,20] {
            measure::<Signed<16>>(n,"old",57*3,vec![])?;
            measure::<Signed<16>>(n,"small",57*2,vec![])?;
        }
        Ok(())
    } else {
        audit()
    }
}
RS
} > "$work/src/main.rs"
cd "$work"
export RAYON_NUM_THREADS=1 RUST_MIN_STACK=67108864
cargo +1.99.1 build --locked -j 2
bin=${CARGO_TARGET_DIR:-$PWD/target}/debug/norm-layout
"$bin" plan > "$out/prices.csv"
"$bin" {old,small}-{16,18,20} > "$out/profiles.csv"
shasum -a 256 {old,small}-{16,18,20}.akita > "$out/roots.sha256"
cat "$out/prices.csv" "$out/profiles.csv"

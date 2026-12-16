#!/usr/bin/env bash
# I0527. One group per catalog. Select the signed contract again on read.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=$(cd "$here/../.." && pwd)
akita=$(cd "$1" && pwd)
work=$2
out="$base/results/weak-pairs"
mkdir -p "$work/src" "$out"
sed "s|path = \"akita/|path = \"$akita/|; /default-run/d; s/akita-fold-check/pair-layout/g" "$base/Cargo.toml" > "$work/Cargo.toml"
sed 's/akita-fold-check/pair-layout/g' "$base/Cargo.lock" > "$work/Cargo.lock"
{
    echo '#![allow(unused_imports)]'
    sed '/^fn plans(/,$d; /^\/\//d' "$here/../causal/layouts.rs"
    sed -e '/type C = Signed<16>/d; /println!("case/d' \
        -e 's/^fn main()/fn audit<C: CommitmentConfig>(dir: String)/' \
        -e 's/for dir in std::env::args().skip(1) {/{/;s|{dir}/pair.akita|{dir}.akita|' "$here/../weak-division/audit.rs"
    cat <<'RS'
fn run<const B:u32>(n:usize, name:&str, width:usize, plan:bool) -> Result<()> {
    if plan {
        measure::<Signed<B>>(n, name, width, vec![])?;
        Ok(())
    } else {
        audit::<Signed<B>>(format!("{name}-{n}"))
    }
}
fn main() -> Result<()> {
    let plan=std::env::args().nth(1).as_deref()==Some("plan");
    if plan {
        println!("case,n,width,groups,recursions,root,total,setup,payload");
    } else {
        println!("case,group,n,width,ambient,carrier,positions,blocks,rows,pm1,pm2,digits,source_log,fold_digits,fold_log,chunks,alpha_l1,alpha_max,recompose,diameter,z_bound");
    }
    for n in [16,18,20] {
        run::<8>(n,"byte",84,plan)?;
        run::<16>(n,"pair",42,plan)?;
        run::<16>(n,"full",84,plan)?;
        run::<6>(n,"six",84,plan)?;
        run::<16>(n,"triple",28,plan)?;
        run::<4>(n,"four",84,plan)?;
        run::<16>(n,"quad",21,plan)?;
    }
    Ok(())
}
RS
} > "$work/src/main.rs"
cd "$work"
export RAYON_NUM_THREADS=1 RUST_MIN_STACK=67108864
cargo +1.99.1 build --locked -j 2
bin=${CARGO_TARGET_DIR:-$PWD/target}/debug/pair-layout
"$bin" plan > "$work/prices.csv"
"$bin" audit > "$work/profiles.csv"
cp "$work/prices.csv" "$work/profiles.csv" "$out"
shasum -a 256 {byte,pair,full,six,triple,four,quad}-{16,18,20}.akita > "$out/roots.sha256"
cat "$out/prices.csv" "$out/profiles.csv"

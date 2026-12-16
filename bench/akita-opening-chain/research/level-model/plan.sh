#!/usr/bin/env bash
# I0535. Signed groups at fixed model area and their actual source profiles.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=$(cd "$here/../.." && pwd)
akita=$(cd "$1" && pwd)
work=$2
out="$base/results/level-model"
mkdir -p "$work/src" "$out"
sed "s|path = \"akita/|path = \"$akita/|; /default-run/d; s/akita-fold-check/level-layout/g" "$base/Cargo.toml" > "$work/Cargo.toml"
sed 's/akita-fold-check/level-layout/g' "$base/Cargo.lock" > "$work/Cargo.lock"
{
    echo '#![allow(unused_imports)]'
    sed '/^fn plans(/,$d; /^\/\//d' "$here/../causal/layouts.rs"
    sed -e '/type C = Signed<16>/d; /println!("case/d' \
        -e 's/^fn main()/fn audit<C: CommitmentConfig>(dir: String)/' \
        -e 's/for dir in std::env::args().skip(1) {/{/;s|{dir}/pair.akita|{dir}.akita|' "$here/../weak-division/audit.rs"
    cat <<'RS'
fn series<const B:u32>(n:usize, name:&str, count:usize, plan:bool) -> Result<()> {
    let width=(252*count).div_ceil(1usize<<(n-20));
    if plan {
        measure::<Signed<B>>(n,name,width,vec![])?;
        Ok(())
    } else {
        audit::<Signed<B>>(format!("{name}-{n}"))
    }
}
fn split<const B:u32>(n:usize, name:&str, plan:bool) -> Result<()> {
    let width=252usize.div_ceil(1usize<<(n-20));
    if plan {
        let low=measure::<Signed<3>>(n+1,"bins",width,vec![])?;
        measure::<Signed<B>>(n,name,width,vec![low])?;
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
    for n in [22,24,20] {
        series::<16>(n,"plain16",1,plan)?;
        series::<8>(n,"plain8",1,plan)?;
        series::<16>(n,"three16",3,plan)?;
        series::<10>(n,"three10",3,plan)?;
        series::<8>(n,"three8",3,plan)?;
        for m in n..=n+1 {
            series::<3>(m,"square3",4,plan)?;
            series::<4>(m,"square4",4,plan)?;
            series::<5>(m,"square5",4,plan)?;
            series::<6>(m,"square6",4,plan)?;
        }
        split::<8>(n,"split8",plan)?;
        split::<10>(n,"split10",plan)?;
        split::<12>(n,"split12",plan)?;
        split::<16>(n,"split16",plan)?;
    }
    Ok(())
}
RS
} > "$work/src/main.rs"
cd "$work"
export RAYON_NUM_THREADS=1 RUST_MIN_STACK=67108864
cargo +1.99.1 build --release --locked -j 2
bin=${CARGO_TARGET_DIR:-$PWD/target}/release/level-layout
"$bin" plan > "$work/prices.csv"
"$bin" audit > "$work/profiles.csv"
cp "$work/prices.csv" "$work/profiles.csv" "$out"
LC_ALL=C shasum -a 256 {plain,three,square,split}*.akita > "$out/roots.sha256"
wc -l "$out"/*csv "$out/roots.sha256"

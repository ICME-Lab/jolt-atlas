#!/usr/bin/env bash
# A signed precommitment followed by the fixed-width frequency table.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=$(cd "$here/../.." && pwd)
akita=$(cd "$1" && pwd)
work=$2
mkdir -p "$work/src" "$base/results/common-layout"
sed "s|path = \"akita/|path = \"$akita/|; /default-run/d; s/akita-fold-check/common-layout/g; s/^opt-level = 1/opt-level = 3/" "$base/Cargo.toml" > "$work/Cargo.toml"
sed 's/akita-fold-check/common-layout/g' "$base/Cargo.lock" > "$work/Cargo.lock"
{
    sed '/^fn measure</,$d; /use std::fs;/d; /^\/\//d' "$base/research/causal/layouts.rs"
    sed '/^fn main(/,$d;s/^type C = Signed<13>;/type C = Signed<16>;/;s/let width=g.profile/let n=g.profile.group.num_vars();let width=g.profile/; /let bytes=TrustedScheduleCatalog/a\
    std::fs::write(format!("{label}.akita"),\&bytes)?;
' "$base/research/layer-groups/plan.inc"
    cat <<'RUST'
fn main() -> Result<()> {
    let v=std::env::args().skip(1).map(|s|s.parse::<usize>().unwrap()).collect::<Vec<_>>();
    let [n,m]=v[..] else{unreachable!()};
    let a=measure("base",n,m,vec![])?;
    measure("pair",20,1,vec![a])?;
    Ok(())
}
RUST
} > "$work/src/main.rs"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$work/target}" RAYON_NUM_THREADS=1 RUST_MIN_STACK=67108864
cargo +1.99.1 build --release --locked --jobs 2 --manifest-path "$work/Cargo.toml"
python3 -Bu - "$CARGO_TARGET_DIR/release/common-layout" "$base/results/common-layout" "$work" <<'PY'
import csv,sys,subprocess,hashlib,concurrent.futures
from pathlib import Path
out=Path(sys.argv[2])
work=Path(sys.argv[3]).resolve()
fields='stage groups n columns digits partial packed images z root recursive setup commit payload catalog geometry'.split()
# Same total cells may be reused for the virtual and explicit slack comparisons.
profiles=[(25,1),(20,29),(21,15),(20,30),(26,1),(20,58)]
def check(shape):
    n,m=shape
    d=work/f'{n}-{m}'
    d.mkdir(exist_ok=True)
    f=d/'log'
    if not f.exists():
        r=subprocess.run([sys.argv[1],str(n),str(m)],cwd=d,capture_output=True,text=True,timeout=1200)
        assert r.returncode==0,r.stderr
        f.write_text(r.stdout)
    lines=f.read_text().strip().splitlines()
    assert len(lines)==2
    result=[]
    for line in lines:
        row=dict(early_n=n,early_width=m,early_cells=m<<n)
        row.update(dict(zip(fields,line.split(','),strict=True)))
        payload=(d/(row['stage']+'.akita')).read_bytes()
        assert len(payload)==int(row['catalog'])
        row['sha256']=hashlib.sha256(payload).hexdigest()
        result.append(row)
    print(*(row[k] for k in 'early_n early_width early_cells digits root setup commit payload'.split()),flush=True)
    return result
rows=[]
with concurrent.futures.ThreadPoolExecutor(2) as pool:
    for pair in pool.map(check,profiles):
        rows+=pair
        with (out/'profiles.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
PY

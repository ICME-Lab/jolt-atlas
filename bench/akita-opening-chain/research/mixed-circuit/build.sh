#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ref="$here/../sink-proof"
source <(sed -n '/^base=/,/^cp .*endpoints.inc/{ /^cp .*endpoints.inc/d; s/sink-proof/mixed-circuit/g; p; }' "$ref/build.sh")
cp "$here/../attention/endpoints.inc" "$here/mixed.rs" "$dst/src/"
sed -i.bak '/^fn dot(/,/^}/d' "$dst/src/shared.inc"
# The preceding test attribute on dot must not apply to content_hash.
sed -i.bak '/^#\[cfg(test)\]$/d' "$dst/src/shared.inc"
sed -e 's/Vec<Frac>/Vec<Atom>/' \
    -e 's/map_or(Frac(E::zero(), E::zero())/map_or((E::zero(), 0u32)/' \
    -e 's/Frac(d.u + d.a\(.*\), -el(gap.into()))/(d.u + d.a\1, gap)/' "$ref/domain.rs" > "$dst/src/domain.rs"
python3 -B - "$ref/main.rs" "$dst/src/main.rs" <<'PY'
from pathlib import Path
import sys
a,b=map(Path,sys.argv[1:])
s=a.read_text().split('#[cfg(test)]')[0]
s=s[:s.index('// Each block exposes')]+ 'include!("mixed.rs");\n'+s[s.index('struct Times'):]
def change(old,new):
    global s
    assert s.count(old)==1,old
    s=s.replace(old,new)
change('two-poles-17/v1','mixed-poles-17/v1')
change('z: [E; 2],\n    tot: [E; 2],','z: [E; 3],\n    tot: E,')
change('ext_challenges::<E, _>(ch, site(40000, 0), 2)?','ext_challenge::<E,_>(ch,site(40000,0))?')
change('mix[0] * tot[0] + mix[1] * tot[1]', 'mix * tot')
change('mix[0] * inv(z[0] - key)? + mix[1] * inv(z[1] - key)?',
       'mix * (z[2]-key) * inv((z[0]-key)*(z[1]-key))?')
change('site(1, 1), 2)?','site(1, 1), 3)?')
change('let z = [zz[0], zz[1]];', '''let timer=Instant::now();
    let z=[zz[0],zz[1],zz[0]+zz[2]*(zz[1]-zz[0])];
    let poles=Poles::new(z,if witness.is_some(){ *POLICY.get().unwrap() }else{0});''')
change('let mut total = [E::zero(); 2];','let mut total=E::zero();')
change('tree: 0.,','tree: elapsed(timer),')
change('let (sum, x, out, pole) = paired(ch, 20 + 100 * i as u32, block.bits(), z, v)?;',
       'let (sum,x,out)=mixed(ch,20+100*i as u32,block.bits(),&poles,v)?;')
change('for k in 0..2 {\n            total[k] += sum[k];\n        }','total+=sum;')
change('block.read(p, d, &x, pole)','block.read(p,d,&x,E::zero())')
change('let pin = args.get(3)', '''let mode=args.get(5).ok_or("missing cache choice")?.parse::<usize>()?;
    if mode>2 { return Err("cache policy".into()); }
    POLICY.set(mode).unwrap();
    let pin = args.get(3)''')
b.write_text(s)
PY
cd "$dst"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$dst/target}" RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864
cargo +1.99.1 test --locked --jobs 2 --bin mixed-circuit
cargo +1.99.1 build --locked --jobs 2 --bin mixed-circuit --release

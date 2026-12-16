#!/usr/bin/env bash
set -euo pipefail
src_dir=$(cd "$(dirname "$0")" && pwd)
here="$src_dir/../swiglu-proof"
source <(sed '/^here=/d; /^cargo /,$d' "$here/build.sh")
cp "$src_dir/partials.rs" src/
python3 -B - <<'PY'
from pathlib import Path
p=Path("src/project.rs")
s=p.read_text()
def splice(start,finish,replacement):
    global s
    a=s.index(start)
    b=s.index(finish,a)
    assert s.count(start)==1
    s=s[:a]+replacement+s[b:]
splice("            let mut down = vec!", "            (\n                Direction", """            let down = across(&channel, &p.d[l*J*D..][..D*J], J);
""")
splice("    let mut a = vec![E::zero(); D];", "fn projected(", """    across(time, &p.x[l*p.c.t*D..][..time.len()*D], D)
}
""")
splice("    w.chunks_exact(D)\n        .zip(v)", "fn hadamard(", """    let parts = scaled.into_iter().map(split4).collect::<Vec<_>>();
    w.chunks_exact(D).zip(v).fold(E::zero(), |s,(row,&a)| s+a*along(&parts,row))
}
""")
p.write_text('include!("partials.rs");\n'+s)
PY
cargo +1.99.1 test --locked --jobs 2 --bin swiglu-proof
cargo +1.99.1 build --locked --jobs 2 --bin swiglu-proof --release
cp "$CARGO_TARGET_DIR/release/swiglu-proof" "$dst/split"

#!/usr/bin/env bash
# Keep the arithmetic, transcript, side checks and native PCS of the 1024 control.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ref="$here/../sink-proof"
source <(sed -n '/^base=/,/^cp .*endpoints.inc/{ /^cp .*endpoints.inc/d; s/sink-proof/strip-proof/g; p; }' "$ref/build.sh")
cp "$here/../attention/endpoints.inc" "$here/domain.rs" "$dst/src/"
python3 -B - "$ref/main.rs" "$dst/src/main.rs" <<'PY'
from pathlib import Path
import sys,re
a,b=map(Path,sys.argv[1:])
s=a.read_text().split('#[cfg(test)]')[0]
s=s.replace('two-poles-17/v1','strips-17/v1')
s=re.sub(r'^const [TR]:.*\n','',s,flags=re.M)
s=s.replace('let mut logits = [0i64; T];','let mut logits = vec![0i64; T];')
s=re.sub(r'\bR\b','H * len()',s)
s=re.sub(r'\bT\b','len()',s)
s=s.replace('let t = Instant::now();\n    let pin =','configure(&args)?;\n    let t = Instant::now();\n    let pin =')
s=s.replace('digest(&[TAG, &mask', 'digest(&[TAG,&(len() as u32).to_le_bytes(),&[policy() as u8], &mask')
s=s.replace('!matches!(local.len(), 0 | 256)','!local.is_empty()')
s=s.replace('format!("terminal {block:?}")','"strip terminal"')
assert 'configure(&args)' in s and '&[policy() as u8]' in s and 'let mut logits = vec!' in s
b.write_text(s)
PY
cd "$dst"
export RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$dst/target}"
cargo +1.99.1 test --locked --jobs 2 --bin strip-proof
cargo +1.99.1 build --locked --jobs 2 --bin strip-proof --release

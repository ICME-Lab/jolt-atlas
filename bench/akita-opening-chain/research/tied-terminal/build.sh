#!/bin/bash
set -euo pipefail
ours=$(cd "$(dirname "$0")" && pwd)
here=$(cd "$ours/../vocabulary-proof" && pwd)
source <(sed -n '/^ref=/,/^cd "\$dst"/p' "$here/build.sh")
cp "$ours"/{terminal,owners}.rs src/
sed -i.bak '/^fn exact(/,/^}/d' src/sum.rs
sed -i.bak '/^    edges: /a\
    term: \&Terminal,
s/exact(ch, p, w, edges)/exact(ch, p, w, edges, term)/' src/joint.rs
sed -i.bak '
1i\
include!("terminal.rs");\
include!("owners.rs");
s/args.len() == 6/args.len() == 7/
s/let tag = digest(.*$/ensure(matches!(args[6].as_str(),"edges"|"stars"),"arm")?;\
    let tag = digest(\&[b"tied-terminal-v1", TAG, \&cat, \&meta, \&input, \&[mode],args[6].as_bytes()]);/
 /let mut p = Data::read/i\
    let tick=Instant::now();\
    let (term,input)=terminal(\&input,args[6]=="stars")?;\
    eprintln!("terminal,{},{}",elapsed(tick),pin(\&[\&input]));
/^            \&edges,$/a\
            \&term,
s/\&edges, None, None/\&edges, \&term, None, None/
 /^    edges: /a\
    term: \&Terminal,
s/chunks, edges, w, r/chunks, edges, term, w, r/' src/main.rs
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$dst/target}" RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864
cargo +1.99.1 test --locked --jobs 2 --bin vocabulary-proof
cargo +1.99.1 build --locked --jobs 2 --bin vocabulary-proof --release

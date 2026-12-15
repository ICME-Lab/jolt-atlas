#!/bin/bash
# Run the ordinary signed-source kernels at the exact W13 point shape.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=$(cd "$here/../.." && pwd)
akita=$(cd "$1" && pwd)
mkdir -p "$2/src/bin"
work=$(cd "$2" && pwd)
sed "s|path = \"akita/|path = \"$akita/|; /default-run/d; s/^opt-level = 1/opt-level = 3/" "$base/Cargo.toml" > "$work/Cargo.toml"
cp "$base/Cargo.lock" "$work/"
{
    sed '/^fn measure</,$d; s/{GroupedGenerationRequest, PrecommittedProducer}/GroupedGenerationRequest/; /use std::fs;/d; s/atlas_state_s16/atlas_roomy_w13/; /^\/\//d' "$here/../causal/layouts.rs"
    sed '/^    let all =/i\
    assert_eq!((n,m,d,pos,b,method,inner,a,g.log_basis_inner(),g.log_basis_open(),g.num_digits_fold()),(30,373,1024,32768,32,128,1,2,13,3,9));\
    let stream = g.fold_challenge_family()?.stream(m*b)?;\
    let interval = akita_params::sis::balanced_digit_representable_bounds(g.log_basis_open(), g.num_digits_fold());\
    assert!(matches!(g.inner_commit_matrix_params().security_route(), akita_params::InnerCommitSecurityRoute::Linf(_)));
    /^    Ok(())/i\
    control(bytes, stream, interval)?;
    ' "$here/../scale-screen/plan.inc"
    cat "$here/control.rs"
} > "$work/src/bin/reference.rs"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$work/target}" RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-3}" RUST_MIN_STACK=33554432
cargo +1.99.1 build --manifest-path "$work/Cargo.toml" --bin reference --release --locked --jobs 2
cd "$work"
"$CARGO_TARGET_DIR/release/reference" 30 373 bank

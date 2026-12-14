#!/usr/bin/env bash
# Assemble a stand-alone driver from the same pinned Akita sources and sumcheck as Qwen3.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=$(cd "$here/../.." && pwd)
akita=$(cd "$1" && pwd)
dst=$2
mkdir -p "$dst/src/bin"
sed "s|path = \"akita/|path = \"$akita/|; /default-run/d; s/^opt-level = 1/opt-level = 3/" "$base/Cargo.toml" > "$dst/Cargo.toml"
cp "$base/Cargo.lock" "$dst/"
# Preserve the common field, transcript encoding, octal polynomial, PCS codecs
# and interpolation, without importing the Qwen3 model or its GPU kernels.
sed -n '/^use akita_config/,/^const CHUNKS/{s/CpuBackend, DensePoly, GroupContext/CpuBackend, GroupContext/;s/collections::BTreeSet, //;p;}
/^#\[derive(Clone, Debug)\]/{N; /struct Signed/p;}
/^impl<const B: u32> CommitmentConfig/,/^}/s/atlas_qkv_w12/atlas_roomy_w13/
/^impl<const B: u32> CommitmentConfig/,/^}/p
/^fn catalog</,/^}/{
 s/PolynomialGroupLayout::singleton(vars)/PolynomialGroupLayout::new(vars, if prev.is_empty() { MATRICES } else { DIGITS })/
 p
}
/^fn scalar(/,/^\/\/ The public model rows/{ /^\/\//d; p; }
/^fn fold(/,/^}/p
/^fn dot(/,/^}/p
/^fn range_test(/,/^}/p
/^fn high_round(/,/^}/p' "$base/research/qwen-fold/main.rs" > "$dst/src/bin/shared.inc"
sed '/^pub(super) enum Column/,$d;s/{Field, One,/{One,/' "$base/src/segment/sumcheck.rs" > "$dst/src/bin/round.rs.inc"
sed -i.bak 's/include!("round.rs")/include!("round.rs.inc")/' "$dst/src/bin/shared.inc"
bin=roomy
if [[ ${AKITA_HEAD:-0} == 1 ]]; then
    bin=head
    sed -i.bak -e 's/{Field, One,/{One,/' -e 's/atlas_state_s16/atlas_attention_s16/' -e '/^fn range_test(/,$d' "$dst/src/bin/shared.inc"
    cp "$here/../attention/endpoints.inc" "$dst/src/bin/endpoints.inc"
    cp "$here/../attention/fraction.inc" "$dst/src/bin/fraction.inc"
    cp "$here/../attention/head.rs" "$dst/src/bin/head.rs"
else
    cp "$here/roomy.rs" "$dst/src/bin/roomy.rs"
fi
shift 2
cd "$dst"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"
cargo +1.99.1 build --locked --release --jobs 3 --bin "$bin" "$@"

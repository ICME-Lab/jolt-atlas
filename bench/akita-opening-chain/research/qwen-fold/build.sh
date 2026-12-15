#!/bin/sh
# Build outside both the ONNX workspace and the unmodified Akita checkout.
set -eu
here=$(CDPATH= cd "$(dirname "$0")" && pwd)
base=$(CDPATH= cd "$here/../.." && pwd)
akita=$(CDPATH= cd "$1" && pwd)
dir=$2
mkdir "$dir"
mkdir "$dir/src"
sed "s|path = \"akita/|path = \"$akita/|" "$base/Cargo.toml" > "$dir/Cargo.toml"
cp "$base/Cargo.lock" "$dir/"
cp "$here"/main.rs "$here"/attention.rs "$here"/attention.metal "$here"/block.rs "$here"/trace.rs "$here"/cover.rs "$here"/cover_read.inc "$here"/cover_claims.inc "$here"/response.rs "$here"/digit_reader.inc "$here"/basis.rs "$here"/pair.rs "$here"/columns.rs "$here"/rotation.rs "$here"/mlp.rs "$here"/gate_projection.inc "$here"/gates.rs "$here"/gate.metal "$here"/hold.rs "$here"/residual.rs "$here"/energy.inc "$here"/leaves.inc "$here"/stage_product.inc "$here"/shift_work.inc "$here"/block_scores.inc "$here"/norm_rows.inc "$here"/key_bits.inc "$here"/counts.inc "$here"/slots.inc "$here"/joint.inc "$here"/late.inc "$here"/terminal.inc "$here"/reciprocals.inc "$here"/packed.inc "$here"/cut.inc "$here"/pooled.inc "$here"/fraction_cut.inc "$here"/qa_selected.inc "$here"/qa.rs "$here"/qa_reads.rs "$here"/head_factors.inc "$here"/linear_planes.inc "$here"/saturated.inc "$here"/qa_pairs.inc "$here"/qa_planes.inc "$here"/qa_channels.inc "$here"/qa_source.rs "$here"/qa_interval.rs "$here"/../attention/endpoints.inc "$here"/../attention/fraction.inc "$here"/low.rs "$here"/range.metal "$here"/moments.metal "$here"/rows.rs "$here"/aligned.rs "$here"/inner.rs "$here"/inner.metal "$here"/rational.rs "$here"/rational.metal "$here"/resident.rs "$here"/sparse.rs "$here"/sparse.metal "$here"/projection.metal "$dir/src"
printf '\n[features]\nmetal = []\naudit = ["akita-transcript/logging-transcript"]\n' >> "$dir/Cargo.toml"
# Keep the existing equality, interpolation and protocol-channel implementation.
sed '/^pub(super) enum Column/,$d;s/{Field, One,/{One,/' "$base/src/segment/sumcheck.rs" > "$dir/src/round.rs"
cd "$dir"
if [ "${AKITA_METAL:-0}" = 1 ]; then
  xcrun clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -Werror -c "$here/resident.mm" -o resident.o
  ar rcs libresident.a resident.o
  CARGO_TARGET_DIR="$PWD/target" cargo +1.99.1 rustc --bin akita-fold-check --features metal --jobs 4 --locked --release -- \
    -L "native=$PWD" -l static=resident -l framework=Foundation -l framework=Metal -l dylib=c++ -l dylib=objc
else
  set --
  if [ "${AKITA_AUDIT:-0}" = 1 ]; then set -- --features audit; fi
  CARGO_TARGET_DIR="$PWD/target" cargo +1.99.1 build "$@" --jobs 4 --locked --release
fi
echo "$PWD/target/release/akita-fold-check"

# I0578 — Exact source contracts and grouped openings

Use the same pinned Akita tree and Rust toolchain as the [readout](../vocabulary-proof/README.md), plus the working sets for [O0276](../deferred-updates/README.md). Run here with absolute paths. Use the original Qwen3-0.6B checkpoint, the little-endian signed vocabulary and 224 output tiles. Leave the generated catalogs outside Git.

~~~sh
set -eu
d="$WORK/width-catalog"
r=../../results/width-catalog
mkdir -p "$d" "$r"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
bash plan.sh "$AKITA" "$d/layout"
"$PY" -Bu screen.py "$QWEN" "$d" "$r"
cmp "$d/layout/W-0-0-12-auto.akita" "$WORK/vocabulary-proof/catalog"
~~~

[plans.rs](plans.rs) uses the existing signed source family and policy from [causal](../causal/layouts.rs) with each width instantiated separately. Always use the specific artifact digest and width. Several widths share a family string. The family string alone does not identify a contract. Retain the original policy at validation and reload the artifact. Names give the scope, count of 3-bit tiles, count of byte tiles, width of the remaining group and source basis choice. Pin the inner basis to the high width for pin, and separately to 8 in an earlier byte group. For the 3-bit group use the automatic choice which produced one digit. Prices give the source planes, the sum of setup row counts weighted by group width, recursive fold count, root and total lengths, and estimated setup and payload. The profiles show actual ring, carrier, digit, mass and positive and negative reach. The negative reach is a magnitude.

[screen.py](screen.py) checks the original digests, replays the folded gain and splits, and verifies the centered residue and signed correction on every exception. The columns in summary.csv for packed_bytes and list_bytes assume ideal bit packing for the signed grid, plus a u32 address and a signed i16 multiplier per disclosed correction. They exclude authentication, codebooks, alignment and reader work. The source_digits column counts digit entries across all padded blocks. The 373 and 625 scopes are conditional. See [O0279](../../../../research/observations/O0279-width-catalog.md) for the assumptions.

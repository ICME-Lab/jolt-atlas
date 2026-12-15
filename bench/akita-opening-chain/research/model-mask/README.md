# Isolated model catalogs

Read [I0311](../../../../research/intents/I0311-model-mask.md) and [O0123](../../../../research/observations/O0123-model-mask.md) first. Set AKITA to an absolute path to the unmodified Akita checkout at b2a2506e0f3b4f86321106d253c4a8521c434e99 and WORK to a new absolute scratch directory. From this directory run with Bash, Python 3.10+ and Rust 1.99.1.

```sh
set -euo pipefail
mkdir -p "$WORK"
export RAYON_NUM_THREADS=1 RUST_MIN_STACK=67108864 VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CARGO_TARGET_DIR="$WORK/target"
sed -e '/^cargo /,$d' -e 's@^here=.*@here=$(cd ../packed-trace \&\& pwd)@' ../packed-trace/run.sh | bash -s -- "$AKITA" "$WORK/build"
bin=$WORK/build/src/bin
sed 's/policy.opening_basis_range = (3,3);/policy.opening_basis_range = (3,3); policy.inner_basis_range = (16,16);/' "$bin/traceplan.rs" > "$bin/shift16.rs"
cargo +1.99.1 build --manifest-path "$WORK/build/Cargo.toml" --bin shift16 --bin traceplan --release --locked --jobs 2
python3 -Bu price.py "$CARGO_TARGET_DIR/release/traceplan" "$CARGO_TARGET_DIR/release/shift16" "$WORK/out"
```

Use [the Q10 grouping](../../results/direct-bins/groups.csv), [the W13 model control](../../results/single-root/control.log) and [the earlier plans](../../results/layer-groups/plans.csv) in the repository. The last assertion allows for the length of the two different family identifiers in the encoded catalogs. No model files or GPU are required.

- `logical.csv` covers every power-of-two m fitting one of the tested odd bases 3 through 259. The two components are centered modulo 2⁶⁴−59. Weight digit mass is exhaustive over the indicated envelope. Products count digit pairs. Transform counts point products for d+e−1 evaluation points. For example the auxiliary field modulo 65537 admits distinct points and recovers each summed coefficient by its signed bound. Evaluation, interpolation, reduction and memory traffic are extra.
- `catalog.csv` has the [packed trace geometry](../packed-trace/run.sh). The pinned response forces log inner basis 16 and one digit. The original and registered inputs use the ordinary policy. The last column describes polynomial count, D, challenge subring size, P, blocks per polynomial H, digit count, log inner basis, image rows h and two challenge counts. First and recursive count witness entries. Setup counts estimated field elements. Payload estimates proof bytes.
- `budget.csv` drops cases with 2R≥m. Z contains both signed products. T registers one shared action per feature, block and image row for every original polynomial. Round h up to a power of two for Tpad. Encode each canonical base-field word by four unsigned 16-bit limbs, translating each active limb by −32768 and accounting for this known offset on recovery. Handle inactive rows by their specified padding. The table prices these source dimensions only.
- `pair.csv` requires that Z and padded T together occupy less than the i16 model. Its three indices join to the catalogs. Pair counts add both proofs. Sent bytes expose every Z image at eight bytes per coefficient. Packet adds both estimated proof payloads to this disclosure. Online reconstruction counts direct input-digit contributions per image coordinate. Commitments, other transcript fields, coefficient formation and reduction proofs are separate.

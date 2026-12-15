# Conditional head costs

Use [the head problem](../../../../research/intents/I0305-head-images.md) and [the limits of the observation](../../../../research/observations/O0121-head-images.md). Use an unmodified Akita checkout at b2a2506e0f3b4f86321106d253c4a8521c434e99 and the Q10 directory containing model and w28.i16 through w37.i16 as in [the earlier Qwen work](../qwen-fold/README.md). The other head uses the shape, signed envelope, and nonzero count in [the archived widths](../../results/low-bit-operators/widths.csv). No Maverick weight file is needed.

Set AKITA and Q10 to absolute paths. Use a new WORK directory. From this directory with Python, NumPy and the Rust toolchain available, build just the catalog driver from [the packed trace recipe](../packed-trace/run.sh) and run the two computations. The last line of the original recipe runs an unrelated sweep.

```sh
export RAYON_NUM_THREADS=1 RUST_MIN_STACK=67108864 VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CARGO_TARGET_DIR="$WORK/target"
mkdir -p "$WORK"
sed -e '/^exec python3/d' -e 's@^here=.*@here=$(cd ../packed-trace \&\& pwd)@' ../packed-trace/run.sh | bash -s -- "$AKITA" "$WORK/build"
python3 -Bu compare.py "$Q10" "$AKITA" "$CARGO_TARGET_DIR/release/traceplan" "$WORK/out"
python3 -Bu gap.py "$Q10" "$WORK/out"
```

## Reading the files

- `qwen.csv` checks the active weights and gains. The hash covers contiguous row-major little-endian i16 weights excluding padding. The gain hash covers 1024 little-endian i32 entries. `heads.csv` fixes both initial comparisons. Use the deliberately conservative 2⁶⁰ pre-gain energy in these two files. In `gap.py`, check this ceiling and then use the sharp one in F2148. The second calculation does not change the initial catalogs.
- `ranks.csv` rounds β up to the next q64 table key for each application D, then chooses the first rank covering q. Compare the [generated table](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-params/src/sis/generated_sis_table/q64.rs) with the [audit](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-params/src/sis/generated_sis_table/policy_audit.csv) after taking the minimum scalar cutoff at equal Dρ and key. `scaling.csv` uses hypothetical 2ᵇ−1 bounds and reports the smallest total. All byte counts there are logical and unpadded. The baseline uses two bytes per original scalar.
- In `plans.csv` each W polynomial has a power-of-two padded output axis and C input columns. Each TA polynomial has a padded Dρ axis and C columns. Give A a separate panel with C≥q. At 16 or 13 signed bits use four or five planes per full-field entry, respectively. Split a canonical unsigned word and subtract half of each radix, restoring that offset on recovery. Explicit zero padding outside the active coordinates must follow the chosen encoding. The first D and rho columns refer to the application, independent of the D inside geometry. Each catalog has one group, opening basis three, a variable inner basis and a successful validated serialization round trip.
- For both catalog files geometry is polynomial count, ring dimension, challenge subring dimension, positions per block, live blocks, inner digits per scalar, log inner basis, inner image rows and two challenge counts. `source_B` uses padded i16 storage. Digits, partials, packed coefficients, images and responses count elements in their own representations. First and recursive count output witness lengths. Setup counts estimated field elements. Commitment, estimated proof payload and catalog artifact are in bytes. Minima of different quantities can be different layouts.
- `planes.csv` counts per-degree copies at fixed coefficient lists. Q10 uses the exact absolute-weight histogram of each row. Maverick uses independent bounds. Products count unsplit digit pairs before any zero skipping or distribution among copies. `derived.csv` retains nondominated pairs of input digit count and number of output planes, pooling planes in powers of two separately for each of 1 or 24 slots. Test eligibility for the selected schedule using one inner digit with log basis 16. The image bounds price a separate table per block and active input digit, sharing the table between identically laid out slots. The upper count gives every physical block all digits of all inputs. The lower count forgets column boundaries. Sent bytes disclose all inner images for the batch and exclude their proof. None of these sizes prices opening the registration of those images.
- `carry.csv` uses random equality factors, an independent mask and three power masks per dimension. Compare both incoming carries against a direct convolution using 144-bit packing. Recheck all geometric shifts by dot products.
- `residual.txt` is an integer test vector in the relaxed normalized-row problem. `witness.csv` records an exact replay and SHA-256 of active row scores as signed little-endian i64. Floating-point arithmetic only proposes row directions and candidate residuals. The selected witness is checked again with integer divisions and a full scan. It is independent of the archival prompt.

The scripts use assertions. Run without Python optimization. Do not interpret the catalog screen as a security estimate, runtime or verified combined protocol.

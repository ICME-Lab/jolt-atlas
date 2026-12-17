# Qwen3-0.6B application checks

Build the [application](../../../../qwen3-proof/) and retain the local scratch directory from the [complete reference](../connected-claim/README.md), including its fixed panel, integer states and ordered lists. Use its existing Python environment. From this directory run the following commands.

```sh
set -eu
app=$(cd ../../../../qwen3-proof && pwd)
export RAYON_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 "$app/prepare.py" "$QWEN/model.safetensors" "$WORK/qwen3-proof/model"
python3 replay.py "$app/target/release/qwen3-proof" "$WORK" "$WORK/panel.csv"
cmp "$WORK/panel.csv" ../../results/shipping/panel.csv
```

Each row hashes every final target H in order as little-endian i32, every leader as an interleaved ID and rounded score in the same encoding, and the predicted IDs. The script compares actual values against the separate implementation. The input and model files remain local. The per-layer bounds come from the converter. Both update bounds use absolute values. The FFN bound adds the two maxima separately. This panel checks inference. Proof trials need a separate reader.

## Original p1001 input and logical counts

From this directory run the following with the local converted model. The example computes exact arithmetic, disclosure and layout counts.

```sh
set -eu
app=$(cd ../../../../qwen3-proof && pwd)
d="$WORK/qwen3-proof"
python3 inventory.py "$d/p1001.json"
pin=$("$app/target/release/qwen3-proof" register "$d/model" "$d/model.reg")
cargo +1.99.1 run --release --locked --manifest-path "$app/Cargo.toml" --example counts -- \
  "$d/model" "$d/model.reg" "$pin" "$d/p1001.json" > "$d/counts.json"
python3 inventory.py "$d/counts.json" "$d/layouts.csv"
```

The [first inventory](../../../../research/observations/O0283-shipping-counts.md) precedes later proof changes. Keep the pinned input for speed comparisons.

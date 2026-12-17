# Text decoder transfer controls

Run from the repository containing [the graph](../../../../research/README.md) on macOS with Python 3.11 or newer, NumPy and clang++. The shape check only needs the standard library. Use an empty temporary directory for a fresh fetch.

```sh
work=$(mktemp -d)
base=bench/akita-opening-chain/research/qwen35-transfer
python3 -B "$base/shape.py" "$work/metadata"
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -B "$base/query.py" "$work/replay"
```

[shape.py](shape.py) reads seven small [pinned sources](../../results/qwen35-transfer/sources.csv), treating the Python references as bytes. Verify their hashes when reusing a metadata cache. It counts large projections, with independent square padding on each axis. Small gate projections, convolutions, norms, scale records, tables, correction directories, traces and proof padding are excluded. Only the text decoder is considered.

[query.py](query.py) reuses the [prime clock](../prime-clock/screen.py), the [tight policy](../../results/raised-clock/retuned.csv), and the [synthetic replay](../feedback-cover/replay.cpp). Check the 64 existing array digests before using its raw query. Width is 128. Each of four clocks has eight patterns of length 4096 at each of two gains. Integer scores use Python integers. Each arm finds the first ladder point above the lower threshold and tests at most two consecutive candidates. Verify both inequalities there, computing the predecessor directly. The reference for physical normalization uses continuous epsilon with Q10 values. The two fixed-point arms use one nearest integer for the stabilizer.

In [query.csv](../../results/qwen35-transfer/query.csv), rounding is relative to each arm's own continuous normalization, read is relative to normalized raw L and recurrence compares normalized L to the floating replay. Total includes all discrepancies to that replay. Isolated compares the two unrounded normalized vectors for the reconstructed arm. Separation compares the delivered Q11 codes divided by 2048. Zeros counts zero input rows before normalization. Second counts rows that advanced one step. The [summary](../../results/qwen35-transfer/query-summary.csv) pools RMS over the four equal length clocks. The two codes affect no feedback in this fixed-drive experiment. Digest equality can depend on the numerical environment used to construct the synthetic directions.

See [storage and normalization](../../../../research/observations/O0313-cross-width.md) and [readout control](../../../../research/observations/O0314-post-write.md).

## Single-pair control

For [O0315](../../../../research/observations/O0315-short-grid.md) set local to the 0.6B snapshot directory containing the pinned model.safetensors file. Use a temporary directory outside the checkout. The two additional models require only [specific public byte ranges](../../results/qwen35-transfer/ranges.csv). The script requires a partial-content response and caches those ranges for local reuse. All offsets are half-open. No model code is executed. This step used 173,888,512 remote payload bytes excluding indices and HTTP overhead.

```sh
python3 -B "$base/weights.py" "$work/ffn" "$local"
python3 -B "$base/short_grid.py" "$work/ffn"
```

The [source reader](weights.py) extracts just 64 corresponding Up and Down channels in each selected layer. The Down panel is strided, so the source range spans its full matrix. [The exact optimizer](short_grid.py) consumes the resulting nine temporary arrays. Its output has the squared operator discrepancies relative to the target, along with squared reference norm, breakpoint counts and a hash of the two signed code arrays. The [summary](../../results/qwen35-transfer/short-summary.csv) takes a square root after norm-weighted aggregation. No local wall times or full-model predictions enter the fit.

## Separating query and state errors

After query.py run the [ablation](ablation.py) with the same numerical environment.

```sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -B "$base/ablation.py" "$work/ablation"
```

The extra replay accepts a fractional gate or a prescribed innovation and retains the original expiration rule. [O0318](../../../../research/observations/O0318-query-radius.md) defines the interventions. Feedback compares the full integer state read with real q to the original reference. Read compares the final delivered code to that same real-q integer state read. The four clock runs are equally sized.

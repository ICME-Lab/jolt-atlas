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

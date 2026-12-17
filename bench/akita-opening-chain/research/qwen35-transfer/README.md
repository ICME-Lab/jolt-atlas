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

## Tied output controls

After weights.py, supply the original vector0-0.proof in the [run 69 archive](../qwen3-soundness/README.md) as fresh. Use the same pinned local 0.6B snapshot, Python and NumPy. The full reader checks its digest and all sampled intersections before scoring. Retain the temporary directory to avoid fetching the two additional embeddings again.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B "$base/tied.py" "$work/ffn" "$local"
python3 -B "$base/cover.py" "$work/ffn" "$local" "$fresh"
```

[tied.py](tied.py) varies the gain and weight precision together for the first screen. [cover.py](cover.py) holds the gain at Q10 for all three grids. Offsets in [the manifest](../../results/qwen35-transfer/cover-ranges.csv) are half-open. The chunk digest in the summary hashes the sequence of 32-byte digests. The two remote complete embeddings require 1,286,471,680 payload bytes. The local tensor requires no network access. The BF16 [histogram](../../results/qwen35-transfer/cover-histogram.csv) uses unsigned 16-bit words. No cached arrays or model source code are required in Git.

See [the results and limits](../../../../research/observations/O0321-tied-scale.md). For each fixed direction, choose the full-vocabulary cutoff using either one or twenty leaders. The histogram choice uses the 257th largest integer gap divided by 8,192 times the sum of 65,536 and ten row radii, then adds one and enforces the step and norm limits. The additional arms try the minimum, half, twice and last index clipped to the valid interval. The best of five chooses the least actual list cost after computing all five. It is an oracle for this panel.

## Lower comparison ceiling

Run [ceiling.py](ceiling.py) after the full embedding scan, with the same three arguments as cover.py. It rechecks the chunk hashes, first and last dot products and previous list sizes. It includes the earlier five steps, integer steps rounded down at ten evenly spaced points from minimum to 256 and the histogram step times i/16 for i from 4 to 20 with half ties rounded down. Clamp below the minimum and omit steps above 256. Evaluate each distinct step once per direction. Within each threshold search, ties have full multiplicity. A candidate requiring more than the entire current byte cost in negative rows alone cannot improve it. The endpoint 0 is tried separately for positive floors. See [the results](../../../../research/observations/O0324-lower-ceiling.md).

## Two-tail step selection

Run [tails.py](tails.py) after cover.py, with the same cache, local model and fresh packet. Keep all 18 original proofs next to fresh. Their digests are verified before decoding. The first three arguments are the same as for cover.py. The scratch run used two CPU math threads. The Python process needs the three previously populated tied tables and makes no network request.

```sh
export VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python3 -B "$base/tails.py" "$work/ffn" "$local" "$fresh"
```

The [comparison](../../../../research/observations/O0328-gap-tails.md) uses one projection per chosen index and a prior exact score product. Each policy chooses its index from the latter alone. No measured auxiliary product influences its own step. Repeated inputs are identified by the exact final direction, steps, leader records and both count arrays.

For [the key-window trade](../../../../research/observations/O0331-key-window.md) run the following on the same synthetic inputs after the earlier controls. The script builds a temporary variant with an independently set lifetime and checks literal expiration and insertion scales separately.

```sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -B "$base/key_window.py" "$work/key-window"
```

## First recurrent layer

For [the trained heads](../../../../research/observations/O0332-trained-heads.md), use the same work directory after shape.py, weights.py and cover.py. Install the Python tokenizers package and set request to demo/request.json from the [compact kit](../qwen3-row-cost/compact.md). The second argument points at the pinned 0.6B snapshot with tokenizer.json. The script checks cached embeddings and fetches only [two additional sources](../../results/qwen35-transfer/trained-sources.csv). Run without Python optimization flags.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python3 -B "$base/trained.py" "$work/first-layer" "$local" "$request"
```

The policy with scale zero fits both the bit count and the window. Other policies fit one window per head at the indicated value precision. The code uses each choice on every token. The summary columns gate, value, clock, clip, expire, integer and read are successive absolute RMS changes measured after the original learned multiplier and SiLU. The tables retain token and normalized-output hashes without redistributing tensor files.

For [the column comparison](../../../../research/observations/O0333-column-plan.md), keep these inputs and install PyArrow. Use the original WikiText-2 raw validation and test splits, then GSM8K main test. See [the shared data setup](../affine-channels/README.md). The script checks all three hashes and the old control digests and reuses the same compilation and data directory. Run it after trained.py has finished.

```sh
python3 -B "$base/column.py" "$work/first-layer" "$local" "$request" "$VALID" "$TEST" "$GSM"
```

In column-plan.csv the 128 multipliers are in natural value order. The scale of channel i is 64G divided by multiplier i. In column-heads.csv each digest covers 1024 sequential post-write directions of width 128 with the selected scale incorporated, before the learned gain and gate.

## Short quotient and recurrent intervention

For [O0335](../../../../research/observations/O0335-short-quotient.md) use the same cached tables and packet as ceiling.py and the committed tails and ceiling CSVs. Costs are pooled over positions independently for each policy. The finite grid is an oracle. The forecast uses just one step.

```sh
export VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python3 -B "$base/quotient.py" "$work/ffn" "$local" "$fresh"
```

For [O0336](../../../../research/observations/O0336-decoder-intervention.md) run the following after column.py. The original study used Python 3.12, NumPy 2.5.5, MLX 0.32.5 and mlx-lm 0.32.2 on Apple silicon. Use the same eight held histories and frozen head schedule. The first step verifies the existing ranges and fills only gaps in the text decoder. Later steps run offline. Keep the aligned work directory when using the earlier shape script.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
cp "$work/metadata/Qwen3.5-0.8B.json" "$work/"
python3 -B "$base/decoder_data.py" "$work"
export HF_HUB_OFFLINE=1
python3 -B "$base/intervention.py" "$work/first-layer" "$local" "$request" "$VALID" "$TEST" "$GSM"
python3 -B "$base/decoder.py" "$work"
python3 -B "$base/next_token.py" "$work"
```

The controls check layer-zero head digests, matched input tokens, residual errors, strict layer loading, an independent prefix, and sampled projection dot products. Probability reductions cover all tied rows. The eight histories contain six WikiText-2 windows beginning at 16000 + 30000i and two GSM8K windows beginning at 0 and 40000. A label is the token following the current position within the same window.

## Tied precision at both ends

For [O0337](../../../../research/observations/O0337-tied-quality.md), reuse the above decoder cache and the earlier full tied tables. The first command below fetches the missing public 4B bytes with range checks, including the original tokenizer. It also checks full reconstructed shard hashes against the pinned metadata. Subsequent steps use local data. Each history uses that checkpoint's tokenizer on the same source text. Preserve the inputs in the work directory for the price study.

```sh
cp "$work/metadata/Qwen3-4B-Instruct-2507.json" "$work/"
python3 -B "$base/four_data.py" "$work"
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
for tag in 08 4
do
    python3 -B "$base/tied_decoder.py" "$work" "$tag" "$TEST" "$GSM"
    python3 -B "$base/tie_quality.py" "$work" "$tag"
done
python3 -B "$base/tie_control.py" "$work"
```

The inputs files record per-depth hidden norms, errors, prefix controls and versions. For each arm the metrics include the reference-to-candidate KL and recorded-token NLL. An input-only arm rounds the selected embedding but retains continuous scoring. An output-only arm uses the original input, Q10 direction and gain, b fractional bits in the tied weights and a final Q10 score. Each paired difference uses 20,000 resamples of the eight full histories at seed 346611. The control script recomputes a different sampled position per history with direct int64 projections and one stable log normalization over all rows.

## Comparison prices at the recorded positions

Use the [same histories and measured hidden states](../../../../research/observations/O0337-tied-quality.md) at each precision. Let packet be the original unmodified run 69 vector0-0.proof. Supply the same work directory as for the tied comparison.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for tag in 4 08
do
    for b in 10 11 12
    do
        python3 -B "$base/tie_price.py" "$work" "$tag" "$b" "$packet"
    done
done
python3 -B "$base/direction_price.py"
```

The [price and capacity comparison](../../../../research/observations/O0339-directed-price.md) uses one unsigned 16-bit low word and a sparse high byte. Each price file in [the results](../../results/qwen35-transfer) has its per-position rows in a separate .csv.xz file. The relaxation is for cost estimation only. The directional check reconciles every pooled list and the translated ceiling. It charges one bit per window or position in the two mixed estimates.

## Wider virtual vocabulary words

For [the 0.6B device replay](../../../../research/observations/O0341-wide-words.md), use the same first two paths as the cover pass, the archived run 69 packet and its sibling files. Keep the original run 78 and 80 CSV files in place.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B "$base/wide_device.py" "$work/ffn" "$local" "$packet"
python3 -B "$base/wide_merge.py"
```

The first script also prices a second independent product descent. The second checks the steps and prices [one mixed table](../../../../research/intents/I0635-merged-words.md) with the old native opening lengths. Zero padding enters the marked count in the mixed table.

After tie_price.py and direction_price.py, keep the exact eight histories and the step grid. For [the precision comparison](../../../../research/observations/O0344-scale-covariance.md) use Python with assertions and the same BLAS settings. Each compressed CSV holds 212784 rows with both positive and outsider counts.

```sh
for tag in 4 08
do
    for b in 12 11 10
    do
        python3 -B "$base/wide_price.py" "$work" "$tag" "$b" "$packet"
    done
done
python3 -B "$base/scale_price.py"
```

The aligned comparison chooses the original rule for h16 and the extended rule for larger h. The fixed comparison holds h across precisions. The table charge is an estimate for the additional count messages under the layout assumptions in the observation.

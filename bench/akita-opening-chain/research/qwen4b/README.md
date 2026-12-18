# Larger Qwen text decoders

Use the complete pinned language decoder, normalization and tied embedding caches described in the [transfer study](../qwen35-transfer/README.md). In particular, finish the two decoder downloads and digest checks used in [O0337](../../../../research/observations/O0337-tied-quality.md). Keep their temporary working directory as `work`. No model data is committed here. Commands start in the checkout root.

## Static envelopes

```sh
base=bench/akita-opening-chain/research/qwen4b
export VECLIB_MAXIMUM_THREADS=3 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3
python3 -B "$base/single.py" "$work"
```

[The sweep](single.py) reads the same byte ranges as the reference decoders and uses NumPy with assertions. Each row sum of squares is exact in FP64 by the operand bound. Use Python integer square roots for the Cauchy bounds. In the last projection use nonnegative chunks whose sums each have fewer than 2⁵³ units and restore their powers of two with Python integers. Cross-check the first row, middle row and maximum row with direct integer sums. Indices start at zero. The `fine8` line uses the full pair at Q40. The three coarser variants change only the bound on the label, with a corresponding prefix shift. The `no_lift` column tests a more conservative reserve of 2⁶⁰ units. See [O0349](../../../../research/observations/O0349-fine-prefix.md).

## Paired FFN trajectories

Use the [O0337 cache](../qwen35-transfer/README.md), including both sets of eight input files, the reference scores and all tensor ranges. Supply the once24 device registration as `reg`, using the pinned digest in the script. Only the registered SiLU runs are read from it. Use the MLX and NumPy versions from [the reference](../../results/qwen35-transfer/inputs4-code.csv) on macOS with clang++.

```sh
home="$work/single-ffn"
mkdir -p "$home"
clang++ -O3 -std=c++17 -Wall -Wextra -Werror -dynamiclib "$base/directions.cpp" -o "$home/dir.dylib"
for tag in 4 08
do
  python3 -B "$base/trajectory.py" "$work" "$home" "$reg" "$tag"
  python3 -B "$base/score.py" "$work" "$home" "$tag"
done
```

[The replay](trajectory.py) validates hashes for the original code, weights, input IDs, final reference and Q5 and Q8 Gate arrays. For integer projections bound absolute partial sums strictly below 2⁵³ before FP64 multiplication. Split a Down input if necessary. Independently recompute selected Gate and Down outputs with integer arithmetic. [The direction check](directions.cpp) uses a floating estimate only to initialize an exact integer bracket. It tests the previous divisor on its own rounded vector. The `moves` field counts rows where the current vector would fail to witness the predecessor. The `stride` field counts divisors above 2³². [The output comparison](score.py) checks the earlier full-vocabulary reference and sampled direct integer products. Compressed [4B](../../results/qwen4b/positions4.csv.xz) and [0.8B](../../results/qwen4b/positions08.csv.xz) CSVs use target positions 1 to 1023. See [O0350](../../../../research/observations/O0350-ffn-transfer.md).

## Full 4B attention

Use the same environment and paths after generating the [bounds](single.py). Keep `dir.dylib` from the preceding commands.

```sh
clang++ -O3 -std=c++17 -Wall -Wextra -Werror -dynamiclib "$base/attention.cpp" -o "$home/attention.dylib"
python3 -B "$base/integer.py" "$work" "$home" "$reg" 4
python3 -B "$base/score.py" "$work" "$home" 4 full g26
```

[The integer decoder](integer.py) constructs the 4B rotary and mass tables and records their digests, projection bounds, direction bands, all shifted gap and Gate tail supports. [The exact crossing](attention.cpp) discards only terms already below the first zero weight, which stay zero at every nonnegative shift. It checks both sides of the crossing. The previous negative shift is handled by a mass above the budget at a maximum. Each group is also sampled by a separate implementation starting from the full prefix. See [O0351](../../../../research/observations/O0351-integer-four.md).

## Recurrent heads at every depth

Use the validation split from the [first-block runs](../qwen35-transfer/README.md) as `validation`. Use the same working directory, including the compiled-source file created by [trained.py](../qwen35-transfer/trained.py). Compile a separate library for this replay. Keep the direction library above.

```sh
python3 -B "$base/allocate.py" "$work" "$validation"
pair="$work/first-layer/pair.cpp"
test "$(shasum -a 256 "$pair" | cut -d' ' -f1)" = 96ebabf15b829c39ad663d6e9e43d84a62e45b978f84d95ce1bb87ba35f0fe86
clang++ -std=c++17 -O3 -dynamiclib "$pair" -o "$home/pairs.dylib"
python3 -B "$base/delta.py" "$work" "$home" "$reg" 08
python3 -B "$base/score.py" "$work" "$home" 08 delta pow5 int5 int9
python3 -B "$base/delta.py" "$work" "$home" "$reg" 08 drive
python3 -B "$base/score.py" "$work" "$home" 08 drive common held key g16 g2 word q896
```

[The allocation](allocate.py) starts at validation token offsets 16000, 36000, 56000 and 76000, with the same text concatenation and tokenizer as the first-block sweep. [The replay](delta.py) recomputes the floating drive from each prefix. Quantize key and query directions by rounding their magnitudes and repeatedly minimizing the loss per unit of released squared norm until they fit. The clock uses cumulative Q32 ticks, a 16-bit fractional address and 257 to 511 mantissas. The innovation library also checks a sample of direct causal pair sums at every head. Preserve assertions for signed arithmetic, rounding, direction and equality of the two read scalings. See [O0352](../../../../research/observations/O0352-delta-scale.md).

## Word projections and scaled Gram certificates

After the `full` control, run the following in the same environment. The first pass checks every recorded layer and computes [column maps](../../results/qwen4b/wordcolumns4.csv). The next two passes check every registered row and price each head, then revisit only misses with a 128 by 128 Gram matrix. Their hashes refer to signed little-endian 64-bit weights before restoring output powers, with any g26 input shifts already restored. Only `row` and `head` need a new vocabulary replay.

```sh
python3 -B "$base/integer.py" "$work" "$home" "$reg" 4 carry
python3 -B "$base/ceilings.py" "$work" "$home" "$reg" 4
python3 -B "$base/gram.py" "$work" "$home" "$reg" 4
for arm in row head
do
  python3 -B "$base/integer.py" "$work" "$home" "$reg" 4 "$arm"
  python3 -B "$base/score.py" "$work" "$home" 4 "$arm" "$arm"
done
```

[The Gram audit](gram.py) bounds all partial sums by the largest diagonal before FP64 GEMM, checks diagonals and sampled integer products, then uses Python integers for squares and ceilings. The direct [head test](ceilings.py) and the sparse fallback are described in [O0353](../../../../research/observations/O0353-word-output.md).

## Aligned paths, physical widths and Gate pages

After both 4B variants and the 0.8B drive study, join all paths. Replay both 4B arms to audit the same integer transitions again. Retain the [0.6B packet inputs](../qwen3-packet/README.md) as `raw`, `inputs` and `verify` for the last command.

```sh
python3 -B "$base/compare.py"
clang++ -O3 -std=c++17 -Wall -Wextra -Werror -dynamiclib "$base/census.cpp" -o "$home/census.dylib"
for arm in row head
do
  python3 -B "$base/audit.py" "$work" "$home" "$reg" 4 "$arm"
done
python3 -B "$base/pages.py" "$home" "$raw" "$inputs" "$verify"
```

[Paired differences](../../results/qwen4b/paired-paths.csv) are second minus first. The join checks equality of reference columns, aggregate scores, winners and targets within each model. Resample eight entire windows with replacement 20,000 times using seed 346611. See [4B](../../../../research/observations/O0354-head.md) and [0.8B](../../../../research/observations/O0355-drive.md). The [Gate search](../../../../research/observations/O0356-pages.md) reuses only the extracted 0.6B lists and the checked 4B key arrays. For [the width audit](../../../../research/observations/O0357-widths.md), unprefixed widths, guards and upper files refer to row. The head audit additionally checks the three wide queries on each selected coordinate. The saved upper nonzero counts use the original split on both arms.

## Suspended answer panel

[I0655](../../../../research/intents/I0655-answers.md) is on hold. The saved inputs follow [the four-order study](../grid-choices/README.md) with the [pinned 4B template](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/raw/cdbee75f17c01a7cc42f958dc650907174af0554/tokenizer_config.json). [The interrupted replay](../../results/qwen4b/choices-suspended.log) used the same integer registration and reference environment as above with the new batched attention entry point. The [compressed NPZ](../../results/qwen4b/choices-suspended.npz.xz) holds only the first 512 length-interleaved final states, their indices in prompt order and the padded token digest. Its uncompressed SHA-256 is `6a063a8e9dbe5278f6f2ec4b415b85d2eabea4fdbbae983bc4c9fda44adff79f`. The other 512 prompts did not complete. [Scoring](choices.py) and [aggregation](choice_summary.py) are unexecuted. No answer-quality result is available.

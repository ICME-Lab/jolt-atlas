# Paired Qwen4 quality labels

Use Python 3 with the standard library. This reads public aggregate and grading metadata only. No checkpoint or output text is required. The [study](https://www.spheron.network/research/qwen4-35b-a3b-quantization-mtp/) publishes the three input files. The script verifies their SHA-256 digests.

```sh
dir=$(mktemp -d)
for f in paired_vs_bf16.csv quality.csv rollouts.csv
do
  curl --fail --location "https://www.spheron.network/research-data/2026-12-12-qwen4-35b-a3b-quantization-mtp/$f" --output "$dir/$f"
done
python3 -B bench/akita-opening-chain/research/bf16-quality/compare.py "$dir"
```

The [results](../../results/bf16-quality/) are for the two SGLang arms. Pair problems, keeping all samples of each problem together. Form a histogram of the FP8 count minus the BF16 count. Raise its generating function to the number n of problems by repeated exact integer convolution. The coefficient at d counts ordered bootstrap resamples with count difference d. The total must be n^n. Take the first cumulative count reaching each of 1/40 and 39/40, then divide by n times samples per problem to get the rate. Lower and higher count problems where the metric fell and rose. A higher truncation count means more cutoffs.

See [O0134](../../../../research/observations/O0134-bf16-quality.md) for conditions and limits.

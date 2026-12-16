# Joint quantization of normalization gains and rotary constants

The [derivation](../../../../research/intents/I0413-grid-sweep.md) and [results](../../../../research/observations/O0137-grid-phase.md) concern a specified matrix approximation. They precede the inference test. Use [the same local checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) as [the projection screen](../digit-budget/README.md). Set MODEL and WORK to absolute paths. Use Python 3.12, NumPy 2.5.5 and a C++17 compiler with 128-bit integers. Run with assertions enabled.

```sh
set -eu
mkdir -p "$WORK/grid-phase" "$WORK/results"
clang++ -O3 -Wall -Wextra -std=c++17 -dynamiclib sweep.cpp -o "$WORK/grid-phase/sweep.dylib"
python3 -B coefficients.py "$MODEL" "$WORK/grid-phase" "$WORK/results"
```

[coefficients.py](coefficients.py) checks the SHA-256 of the checkpoint then reads the 56 query and key gain tensors directly. It computes 64 frequencies using the configuration's base and double precision. Round sine and cosine to the Q20 target with floor after adding a half. Separate-factor controls round directly from the initial gains and phases with the same tie convention. The joint fit uses the larger magnitude at a half tie after sign alignment. The zero vector remains a valid competitor.

[sweep.cpp](sweep.cpp) enumerates distinct nonzero prefixes after grouping equal rational thresholds. Test a seed phase vector by rounding at scale 127/2²⁰. For each surviving prefix, maintain the nearest gains using a heap of their lower thresholds. The heap stays untouched on pruned prefixes. Each key compares an odd integer divided by the absolute gain with the common scale, using cross products. Recompute nearest phases from the best gains and assert that the objective is unchanged. Crossings exclude the origin, tested excludes the seed, and moves counts single decrements after initializing the heap. Check 64 signed 2-by-3 problems at four denominators against all factors of magnitudes up to 2 and 3.

For each precision, the scratch binary begins with 64×112 little-endian signed 16-bit gains, then 64×2×4096 signed bytes of phases. Within a frequency the gains are ordered by layer, Q then K, low then high. Store all cosines followed by all sines. Only digests and aggregate statistics are retained here. In the [per-frequency records](../../results/grid-phase/frequencies.csv), norm2 and error2 are squared sums before dividing by 2⁸⁸. The [summary](../../results/grid-phase/coefficients.csv) takes a ratio of sums across frequencies. The remainder digit count uses every position and every head. It does not include coefficient registration, verification work or an opening.

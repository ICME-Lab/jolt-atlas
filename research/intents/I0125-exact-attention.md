---
id: I0125
from: [I0001, I0082, I0084, I0098, I0124]
keywords: [quantized Attention, exact rounding, causal QK, zero-weight pruning, adaptive integer width, Metal]
---

# Where can we reduce quadratic work in quantized Attention while preserving rounding?

At 1,024 positions there are 16 heads, 28 layers and 128 dimensions per head. Causal QK and AV each involve 28×16×1024×1025/2×128 = 30,094,131,200 products. Currently the prover and verifier both compute identical integer Attention from public Q, K and V. Cost rises rapidly with row count. This optimization is independent of reducing the intermediate values that must be public.

We want to use rowwise processing and parallel partitioning from [FlashAttention](https://arxiv.org/abs/2205.14135) and [FlashAttention-2](https://arxiv.org/abs/2307.08691). We also compare threshold-based skipping in [BLASST](https://arxiv.org/abs/2512.12087) and integer methods in [I-BERT](https://arxiv.org/abs/2101.01321) and [SageAttention](https://arxiv.org/abs/2410.02367). Here the weight range, exponential table and rounding are already fixed.

For row maximum score m, the integer weight for score s is e[min(4095, ⌊(m−s)/2²⁰⌋)]. The registered e equals 127 at index 0, is positive from 0 through 62 and is zero everywhere from 63 onward. A difference of at least 63×2²⁰ lets us omit this term from AV products and the denominator sum. Skipping QK work to find the maximum itself needs separate justification. We also check whether integer weights computed from an interim maximum allow uniform rescaling later.

Each product has two signed 24-bit inputs. A score has absolute value at most 2⁵³ and the numerator at most 1024×127×2²³. Check the table bound, lower denominator bound and rounding of negative values. If smaller bounds depending on actual inputs are inexpensive to compute during proving, narrower types can cover those parts. Acceptance requires exactly the original outputs on identical inputs and acceptance by the original verifier of a byte-identical proof.

## Rounding before fixing the maximum

See [Lean](../Akita/ExactAttention.lean) F0475–F0485. With maximum 0 and differences 0 and 2²⁰−1, both entries use 127 at the start of the table. If the maximum later rises to 1, one becomes 127 and the other 117. Uniform rescaling of the original weights cannot reproduce this. Compute each query’s causal scores first, then fix the row maximum before looking up integer weights.

## Conditions for reducing work

- Let Aᵢ be the maximum absolute value in column i of K. If Σᵢ |qᵢ| Aᵢ is below 2³¹, products and partial sums against all keys for this query fit signed 32 bits. Aᵢ includes future positions only for bounding. Actual products and maxima cover positions through the current one. Compute differences in 64 bits.
- Let B be the maximum absolute value in V and d the integer weight sum. Every numerator partial sum has magnitude at most Bd by nonnegativity of weights. A term attains the maximum score, so d≥127. Accumulate in 32 bits only if Bd is below 2³¹. Final division preserves the original floor operation even for negative inputs.
- If the bound is exceeded, the GPU splits a sum of 4 products into two parts at bit 25, sums them separately across 32 lanes and reconstructs in 64 bits. It also uses 64 bits for weighted V sums when necessary. Boundary tests include negatives, ties, actual width switches and indices 62 and 63.
- The GPU uses one group of 128 threads per query and head. Store at most 1,024 scores and weights in shared memory without materializing the full table in main memory. The host also works one row at a time. The Attention interval includes bounding, normalization and rotation, plus buffer copies and synchronization on GPU.

See [product counts by layer and head](../../bench/akita-opening-chain/results/qwen3-fold/attention-bounds.csv). Skip products with V when the table entry is zero. The number of QK operations for scores remains unchanged. The following mathematical counts per recomputation differ from GPU instruction counts.

|Positions|Causal pairs|Nonzero weights|Head bounds fitting 32 bits|Query bounds fitting 32 bits|
|---:|---:|---:|---:|---:|
|54|665,280|255,422|446/448|24,192/24,192|
|216|10,499,328|2,549,268|431/448|96,768/96,768|
|1,024|235,110,400|26,836,832|396/448|458,752/458,752|

At 1,024 positions we skip 26,659,016,704 products with V. On the V side Bd also fit 32 bits for all queries. These observations cover 3 requests whose system messages repeat the same text. Check bounds on other inputs too.

## Measurements with the same proof

See [whole-process timings, breakdown and peaks](../../bench/akita-opening-chain/results/qwen3-fold/attention-times.csv). We used an M3 Pro and 4 CPU workers. Across 3 execution orders each method occupied each position once. We checked all 27 proofs against the original 4 files and successfully verified all 27 in fresh processes. Only 8 public files were available to verification. In audit mode every output matched across the original computation, automatic widths on CPU and GPU and forced 64-bit paths on CPU and GPU.

Times and peaks are medians over 3 runs each. Proving uses CPU and Metal, varying only the public Attention method. It excludes model registration, ordinary generation and trace construction. Each run reads weights, checks commitments, reads the packed stream and public intermediates and writes proof files. Verification used a GPU-independent executable for original and parallel CPU methods and a GPU-enabled executable for Metal. Overall times use /usr/bin/time -l in 0.01-second units. Breakdowns use elapsed host time.

|Positions|Public Attention|Proving s|Of which Attention s|Verification s|Of which Attention s|Prover peak B|Verifier peak B|
|---:|---|---:|---:|---:|---:|---:|---:|
|54|Original|4.86|0.1201|0.22|0.1205|1,704,596,800|48,661,568|
|54|Parallel CPU|4.77|0.0390|0.14|0.0380|1,705,497,984|53,216,640|
|54|Metal|4.77|0.0494|0.21|0.1106|1,706,464,448|133,678,976|
|216|Original|11.28|1.8106|2.18|1.8219|2,025,199,680|142,902,592|
|216|Parallel CPU|9.72|0.2552|0.62|0.2570|2,020,169,664|145,131,072|
|216|Metal|9.64|0.1810|0.62|0.2534|2,020,726,784|228,558,848|
|1,024|Original|67.81|37.9949|40.01|38.2387|3,546,194,944|578,209,920|
|1,024|Parallel CPU|32.95|3.2820|4.89|3.2301|3,534,317,312|576,129,152|
|1,024|Metal|30.83|1.2081|2.92|1.2569|3,486,196,608|672,222,464|

At 1,024 positions overall proving sped up about 2.20× and verification about 13.70×. Metal verification adds about 94 MB to peak memory. Short sequences cannot recover extra initialization and buffer costs. Even at 216 positions verification took about as long as parallel CPU verification. The comparison combines processing order changes, narrow products, skipping zeros and parallelism. It cannot isolate one effect. Intermediate transmission volume, the verifier’s need to process every layer and model conversion accuracy remain unchanged.

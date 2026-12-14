---
id: I0082
from: [I0008, I0013, I0031, I0058, I0080, F0069]
keywords: [attention, positional rotation, value reuse, token IDs, causal mask]
---

# Which inputs still allow fewer V products after positional rotation?

The [comparison across all causal positions](../../bench/akita-opening-chain/results/qwen3-fold/attention.csv) checked every first-layer output for 16 heads, 1,024 rows and 128 components on each input. Compare the number of positions with nonzero exponential weights to the number of nonzero sums after sharing V rows. Multiply each count by 128 to obtain scalar multiplication counts.

|IDs|By position|By ID|Last row only|
|---:|---:|---:|---:|
|1|6,007,800|16,384|11,390 → 16|
|98|1,808,774|497,162|5,080 → 725|
|402|1,857,053|869,019|3,674 → 1,519|
|1,024|1,450,000|1,450,000|2,482 → 2,482|

With 98 distinct IDs, the dense lower triangle takes 1,074,790,400 products, while using every ID in every row takes 205,520,896. Counting only nonzero entries reduces 231,523,072 products to 63,636,736. This requires indexed access from positions and integer sums. With all IDs distinct, looping over every ID in every row takes roughly twice the work of the lower triangle. It is better to skip IDs before their first occurrence and use rows that occur only once directly.

Identical V values for identical IDs depend on the assumptions of this first layer. From the second layer onward, preceding contexts differ. All QK operations and exponential lookups needed to compute coefficients remain. [Matrix contraction](I0080-block.md) and weight sharing are possible even on sequences without repetition.

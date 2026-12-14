---
id: I0058
from: [I0007, I0008, I0017, I0024, I0028, I0032, I0052, I0053, F0005, F0053]
keywords: [Qwen3, token deduplication, QKV projections, RoPE, Fold coefficients, integer inference]
---

# How far can we share computations arising from the same token?

In [Qwen3 integer computation](../../cuda/qwen/forward.cu), the token ID alone determines the embedding, initial normalization, Q/K/V projections, and per-head normalization of Q/K. For the same model, it should suffice to prove rows derived from the same ID once, including rounding residuals and square root witnesses. RoPE and context-dependent attention are the first operations that need these values restored to their respective positions.

Let a(t) be the ID at position t and f the result at a given stage. If we need Σ_t c_t f(a(t)), we can sum c_t for each ID first. In negacyclic Fold, c_t is the coefficient polynomial shifted by that row index. If the input and mapping are public, the verifier can compute the same sums. For a private mapping, separately prove the binding of original IDs, embeddings, and occurrence positions. A proof taking only an existing hidden state as input must not assume ID equality. Different IDs need not have equal values.

## Local computation in practice

We used the [model from I0053](I0053-weight-digits.md) with the [Q14 settings](../../bench/qwen3_segment_input.py). We compared 3 inputs, the [original input](../../bench/akita-opening-chain/results/qwen3-v15-cpu-chain.tokens), the first 1,024 tokens of the [README](../../README.md), and IDs 0–1,023. The README Git blob was 76f8b78661dedc1a490ca327859977f080dcffa0. We used tokenizer.json from the same checkpoint without adding special tokens.

| Input of 1,024 rows | Distinct IDs | Dense Q/K/V products | Extra products for separate sparse high corrections | Nonzero Fold coefficients after grouping |
|---|---:|---:|---:|---:|
| Existing example | 98 | 411,041,792 | 770,966 | 5,525 |
| README | 402 | 1,686,110,208 | 3,162,534 | 18,136 |
| All distinct | 1,024 | 4,294,967,296 | 8,055,808 | 41,984 |

The [checks](../../bench/akita-opening-chain/results/qwen3-token-fold.csv) compared integer inner products computed for all rows with inner products of the low 1-byte digits computed only for distinct IDs plus sparse high-digit contributions. All agreed before rounding. Dropping corrections changed at least 715,595 elements in each example even after rounding. Both the 1,024 × 4,096 elements obtained by placing Q, K immediately before positional rotation alongside V and the results of contracting the rows to 64 using the [first set of challenges](I0057-parity.md) agreed. Hashes in the table are SHA-256 of row-major little-endian int32. This checked only computational agreement.

We examined all 151,936 embeddings through the first normalization. Outputs ranged from −8,902 to 7,555. After subtracting each channel's minimum, representing the difference up to its maximum required 11 bits for 969 channels, 12 bits for 38, 13 bits for 13, and 14 bits for 4. No token had all components within a signed byte.

## Limits of applicability

- Even after grouping equal values across occurrence positions in the existing example, later steps need all positions. Relative to the dense product count of the seven projections across all 28 layers, sharing just the first Q/K/V saves less than 1%. When all IDs differ, indexing only adds overhead.
- Computing and binding results for the entire vocabulary at model registration requires a table of 151,936 × 4,096 elements, large compared with the 1,024 × 4,096 projection weights. Compare with proving only requested IDs on demand and reusing only verified IDs.
- Summing coefficients for identical IDs changes the original challenge distribution. Reproducing the original Fold value does not justify treating those sums as fresh independent randomness for extraction.

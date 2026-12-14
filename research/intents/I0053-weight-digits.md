---
id: I0053
from: [I0015, I0016, I0018, I0036, I0038, I0052, F0005]
keywords: [Qwen3, Q10, balanced digits, sparse corrections, weight commitments, 8-bit weights, exception correction]
---

# Can we represent Qwen3 weights exactly using only short digits and exceptions?

Keep the [existing Q10 conversion](../../bench/qwen3_segment_input.py). Split weight w into a balanced low digit l and a high correction h as w = l + B h. If inference and Akita responses use the same digits, which scans can we eliminate by processing only nonzero h? Fixed weights allow us to examine exception positions, row centers, and digit shortness once. Distinguish the canonical representation used to bind the model, the corrections read each time, and the width of the response itself.

## Example with fixed integer inference

For all 28 layers of [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca), we counted q, k, v, o, gate, up, down in that order. Matrices in the [summary table](../../bench/akita-opening-chain/results/qwen3-q10-fold.csv) use output channels as rows and input channels as columns. Converting BF16 to integers with floor(1024 w + 0.5) and concatenating them in that order as row-major little-endian int16 gave SHA-256 `2ae235a7f057ecdb56d771bf75d6d03079ae15331d241546b332900fdb01db6b`. We excluded embeddings, normalization coefficients, and the final vocabulary projection.

None of the 196 matrices fit in 8 bits. The overall range was −1264 to 1128. Taking l in [−128,127] allowed exact reconstruction of all 440,401,920 values. Of the 574,888 nonzero h values, 573,544 had absolute value 1 and the maximum magnitude was 5. The nonzero count for a b-bit low digit is exceptions〈b〉, giving 15,619,265, 12,354, and 412 for b = 7, 9, 10 respectively. Wider digits reduce correction work but lose the advantage of retaining a single signed byte.

## Potential savings

- Storing weights as int16 takes 880,803,840 bytes. Packing them into 12 bits takes 660,602,880 bytes. Using 1 byte per low digit and, for each correction, 3 bytes for its position within the matrix and 1 byte for its value takes 442,701,472 bytes. These counts exclude index and alignment overhead.
- When multiplying high and low digits separately as in the [existing projection computation](../../cuda/qwen/attention.cu), we can replace 440,401,920 high-digit products per digit of each input row with 574,888 corrections. Do not round before correction. All low-digit products and final rounding remain, with added position reads, irregular additions, and wide accumulations. Implementations already multiplying in a single digit do not see the same reduction.
- If high digits can be public, a linear read of the weights may require only the sum of an Akita opening for the low digits and a public correction. This requires authenticating positions and values, accounting for the verifier's cost of reading corrections, and binding the same integer model. Compare separately with private corrections.

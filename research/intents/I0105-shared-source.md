---
id: I0105
from: [I0097, I0099, I0100, I0103, I0104, F0260, F0288, F0293]
keywords: [resident weights, Akita, row contraction, Metal, shared buffers, sparse Fold]
---

# Can Akita input and row contraction share a single weight table?

In the [I0103](I0103-aligned.md) layout, write the row within a tile as 128h+l and the column as 128u+2m+b. Here h,u use three bits each, l seven bits, m six bits and b one bit. The physical index is 2¹⁷u+2¹⁰l+16m+2h+b. Split a column into eight streams, have each worker fix h and read successive l, then sum adjacent groups of four streams with the same b. This yields the 512-row multiply-adds used by [I0100](I0100-limbs.md). Use wide integers only for the final combination.

Keep coefficients in 1,024-row order. Check column sums of absolute values including tile padding. The 128-row partial sums, 256-row sums and 512-row sums are each bounded in magnitude by the sum of absolute values over 512 rows. Avoid the same 32-bit additions for models failing this bound.

To judge whether a single layout suffices, include rows selected by embedding IDs, trailing zeros, initial reordering, file reads on the second request, tables actually received by Akita and subsequent sparse Fold. Do not assume weights already reside on the GPU for the first request.

## Results and conditions

[F0294–F0298](../Akita/Resident.lean) check bidirectional conversion between physical coordinates and rows and columns, the 128-row stride, sufficient conditions for replacing terms from previously read tiles and the tile count. Sum safety uses [F0263](../Akita/Limbs.lean).

Apple M3 Pro measurements for [Japanese](../../bench/akita-opening-chain/results/qwen3-fold/balanced-jp.csv) and [English](../../bench/akita-opening-chain/results/qwen3-fold/balanced-en.csv) isolate row contraction for all 569 tiles. Medians cover 12 runs including centering the same extension field coefficients. All three methods matched the prover for all 582,656 columns on every run.

|Operation on 16-bit tables|Japanese ms|English ms|
|---|---:|---:|
|Standard layout, one thread per column|12.070|11.235|
|Standard layout, eight threads per column|10.561|10.878|
|Akita layout, eight threads per column|9.347|9.400|
|Reordering from standard layout alone|20.133|18.797|

The initial comparison for [Japanese](../../bench/akita-opening-chain/results/qwen3-fold/shared-jp.csv) and [English](../../bench/akita-opening-chain/results/qwen3-fold/shared-en.csv) also changed thread counts. The middle two rows above use the [same function](../../bench/akita-opening-chain/research/qwen-fold/projection.metal) changing only read locations. Recovering a single reordering cost from this difference alone would take about 17 Japanese or 13 English requests. Actual initial preparation runs on the host, so this estimate gives no overall runtime break-even point.

## Connecting to proof generation

The [shared array](../../bench/akita-opening-chain/research/qwen-fold/resident.rs) occupies 1,138 MiB after padding the final 640 vocabulary rows. After the first weight read, check sums of absolute values for each half of every column. [Pass each of the 38 groups to Metal from the same pointer](../../bench/akita-opening-chain/research/qwen-fold/resident.mm) and retain the array until computation finishes. Use [Apple’s reference to an existing buffer](https://developer.apple.com/documentation/metal/mtldevice/makebuffer%28bytesnocopy%3Alength%3Aoptions%3Adeallocator%3A%29). Supply the same integer sequences to Akita commitment and sparse Fold. Digit tables and inference weight reads are separate.

- Processing Japanese then English, split rows at seven bits and expand into the extension field at depth 7. The first request read 598,329,536 input bytes for low eight bits and corrections and the second read 0 bytes. Weight commitments for opening handles numbered 38 and 0 respectively. The 12 and four tiles visited by the existing vocabulary check use host partial sums, so the GPU reads only 557 and 565 tiles.
- Reverse the order and switch to signed 16-bit input, a five-bit split and depth 9. The first request read 1,191,968,768 bytes and the second 0 bytes. In both orders, each request’s proof matched the [reference results](../../bench/akita-opening-chain/results/qwen3-fold/checks.log) byte for byte.
- In the [file disconnection test](../../bench/akita-opening-chain/research/qwen-fold/resident.py), we moved the dedicated input directory after the first read and continued with two requests at a seven-bit split and depth 4. Both proofs matched even though the input files could no longer be reopened. A separate test placing 512 copies of 2,047 in the first column was rejected before reaching the GPU.

We eliminated a separate file read for row contraction and a 24 MiB or 8 MiB copy of selected tiles. Partial sums contracted over the low bits occupy 1.5 MiB or 0.5 MiB at a seven-bit split. Each request reads weights from memory and Akita’s subsequent ring operations access them too. Inference and Trace read weights separately. These results hold for retention within a single process, with the two openings executed independently.

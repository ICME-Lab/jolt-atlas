---
id: I0114
from: [I0001, I0072, I0088, I0098, I0103, I0104, I0111, I0112, I0113, F0125, F0127, F0370, F0372]
keywords: [packed 3-bit digits, sparse Fold, negacyclic shifts, paired accumulation, Metal]
---

# Can we compute sparse Fold directly from a request’s 3-bit tables without reordering?

Independently of the [conditions for adding weights in 16 bits](I0112-lanes.md), request-specific digits are known from the outset to lie between −4 and 3 inclusive. We investigate whether 16 bits suffice across all 16 blocks of each of 7 columns, including sums across columns.

[Akita’s CPU implementation](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-cpu-backend/src/sources/poly_helpers/windowed_accum.rs) reads windows together along subring shifts and reduces sign handling to addition. [Tiled GPU transposition](https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/) exploits contiguous reads. The question is how directly both techniques apply to naturally ordered packed 3-bit witness tables.

Write coefficient positions as (b, r, i, k), where b is the block, r the position, i the subring degree and k the residue preserved by shifts. Let S be the subring dimension, H the embedding stride and P the position count. Akita’s physical order is (b,r,i,k) and the original digit table order is (b,i,r,k). For a standalone digit group and the left and right sides of a two-request batch, (S,H,P) equals (64,16,1024), (128,8,1024) and (128,2,4096) respectively. All satisfy SHP=2²⁰.

With U=Xᴴ, multiplying by Uʲ preserves x=rH+k. We can therefore read several adjacent positions along x together. Using Xᴴˢ=−1 and keeping positive and negative copies of each row only in local memory incorporates sign and wraparound into an index modulo 2S. Write only the result in Akita order, without transposing the whole input or expanding it to 8 bits.

The [challenge configuration](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-challenges/src/config.rs) can include ±2. Prove conditions for exact signed 16-bit computation of all digit table outputs, the correspondence of reads for different subring sizes and uniqueness of final writes. Compare single-position and multi-position processing under identical challenges while preserving the standard proof.

## Effects of grouping positions and combining additions

[Proved formulas F0381–F0393](../Akita/PackedResponse.lean) verify index correspondence and bounds on every partial sum. Window accesses keep positions separate and adjacent pairs share shifts and signs. Check for at most 112 blocks, each with 31 unit shifts and at most 11 shifts of magnitude 2. The largest absolute digit is 4, so even intermediate sums stay within 112 × 4 × (31 + 2 × 11) = 23,744.

Accumulate x + 65,536 y in one signed 32-bit integer. Its maximum absolute value is 1,556,110,528. Reinterpret the final low 16 bits as signed, subtract that value and divide the remainder by 65,536 to obtain y. Taking the upper 16 bits directly is off by one for negative x. This correction is needed only once at output. Two additions per digit and two window reads become one each. Reading all original 3-bit columns, registration costs and recursive stages remain.

In the [first two methods](../../bench/akita-opening-chain/results/qwen3-fold/digit-fold2.csv) the effect of increasing width varied by layout. Here are [three methods remeasured under identical conditions](../../bench/akita-opening-chain/results/qwen3-fold/digit-fold3.csv). Values are median GPU kernel times in milliseconds on an Apple M3 Pro. We warmed up each request and layout before timing all 6 permutations.

|Request|1 position|Read 64 together|Read 64 and add in pairs|
|---|---:|---:|---:|
|Standalone Japanese|21.630|21.884|7.702|
|Standalone English|21.617|21.888|7.698|
|Joint opening, Japanese on the left|16.569|17.456|6.231|
|Joint opening, English on the right|19.218|17.450|6.220|

The third method needed 16, 32 and 32 KiB of local scratch memory. Each layout produces 1,048,576 coefficients. Bounds derived from actual shifts were 22,848 standalone and 13,888 per side jointly. We can use the 42 MiB input directly without a 112 MiB transposed table. This does not imply the original method always allocated such a table.

Every GPU response matched standard Akita with the same challenge. The reduction, opening and paths for both requests were byte-identical to their previous versions. The unchanged verifier accepted all 4 cases. GPU use covers weight row reduction and root weight and digit responses. These ratios cannot predict speedups for communication, the entire proof or other hardware.

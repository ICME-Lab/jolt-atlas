---
id: I0096
from: [I0013, I0038, I0052, I0088, I0089, I0091, I0094, I0095, F0203, F0208, F0238, F0239]
keywords: [extension field, Fold, packed digits, memory traffic, lookup tables, sumcheck]
---

# How far into extension field folding can we keep the tables at three bits?

For the first two bits of the equality weights, four cells give 4,096 possible words. At the next bit, contributions from words at different positions still separate additively. Once the unknown point is fixed, split each existing word table value v into v−rv and rv. Instead of addressing all 2ᵏ cells together, look up a word contribution at each of 2ᵏ⁻² addresses. All tables with the same signed digits can share this scheme.

The next r arrives only after the message for each round is ready. Compare rereading the original words when folded values are needed with writing them incrementally and reading them in the next round. Record actual table storage, accesses outside cache and the cost of summing contributions from all addresses. Distinguish original data used by the PCS from short tables used for reduction.

## What the runs confirmed

See the [equations](../Akita/Residency.lean), [read implementation](../../bench/akita-opening-chain/research/qwen-fold/response.rs) and [results](../../bench/akita-opening-chain/results/qwen3-fold/residency.csv). We study the LLM sumcheck before Akita opening. Use signed digit d plus 4 to form addresses. With the first two challenges, compute signed evaluations for all 4,096 words, then update each position’s contribution as above. For the nonnegative digit evaluations needed by the gate, simply add 4 at the end. Use reflection only for [range polynomial contributions](I0095-reflection.md).

For the same Japanese proof covering all 28 layers, 16 inputs and 11 response tokens, commitments, reductions, openings and auxiliary values matched byte for byte across k=2…10. Here k counts challenges consumed before first writing combined digit results to a table. D has 4×2²⁴ cells. The 171 active planes across the three H tables each have 2¹⁸ cells. N=111,935,488. Include unused H planes in the original data because they are opened too.

|k|Extension field tables MiB|Lookup tables MiB|Total including three-bit source MiB|Main scan with all lookup hits MiB|Main scan counting all lookup traffic MiB|
|---:|---:|---:|---:|---:|---:|
|Previous D 2 / H 1|598|Separate|822 plus temporary storage| | |
|2|427|0.001|469.00|2602.02|3456.02|
|4|106.75|0.125|148.88|760.58|2041.58|
|6|26.69|0.5|69.19|360.27|2495.27|
|7|13.34|1|56.34|320.24|2882.24|
|8|6.67|2|50.67|320.24|3309.24|
|9|3.34|4|49.34|340.25|3756.25|
|10|1.67|8|51.67|370.28|4213.28|

Previously, the original digits took 112 MiB each for reduction and PCS. We now use [SignedBlockPoly’s decoded_i8](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-cpu-backend/src/sources/signed_blocks/owned.rs) to decode only the necessary portions of the same 42 MiB array. At seven rounds, the three-bit stream matched the previous proofs for both Japanese and English. Storage counts use array element counts or allocated capacity. Weights, coefficients, decoding buffers, temporary storage for other stages, internal Akita arrays and allocator overhead are additional. These figures exclude overall process peak memory.

## How long should we defer writing?

An intermediate table at depth j takes Vⱼ=16N/2ʲ bytes. Write it, read it to produce the message and read it again after receiving the challenge. Revisiting the original digits instead costs 3N/8 bytes plus one 16-byte lookup per four cells. If m is the fraction of lookup traffic counted as external transfers, deferral pays when 3Vⱼ > N(3/8+4m). At m=0 the choices tie at j=7. At m=1 deferral pays through j=3. This calculation assumes particular access sizes and counts. It cannot directly predict cache line waste, parallelism or runtime.

- The last two columns exclude shared work on the first two messages. Read the original data once per round from round three through k and once more to build the table after challenge k. Only k=2 uses one lookup per two cells. Thereafter count each table three times until D ends at depth 24 and H at 18, counting the last single element twice.
- Each round requires additions. For k=7, final reconstruction sums 16 word contributions per 64 cells. Table updates take 65,600 products including the initial 64. The last two columns exclude lookup table construction, initial distributions, signed matrices, the numerical part of H, computations unrelated to digits and the final opening.
- Late in D, the outer loop traverses nine evaluation points. extra_dense_tail_reads counts logical bytes for eight extra reads of the same digits. sparse_endpoint_reads counts points for the special read of the winner’s nine digits. Both are excluded from the last two columns. Compare capacity and transfer volume separately.

## Combining different computation methods

Later changes retain three storage terms from this table. Handling round three with [moments](I0102-moments.md) temporarily requires two 576 KiB tables in Rust. Each set of 14 H planes gets an additional read. The configuration [sharing with Akita](I0103-aligned.md) also retains 4.75 MiB for opening after round one and up to 5.15625 MiB later. These amounts are absent from the table above. The Metal measurement code preallocates and reuses maximum capacity for each configuration, so GPU allocations cannot be inferred from this table.

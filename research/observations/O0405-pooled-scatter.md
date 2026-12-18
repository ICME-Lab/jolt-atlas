---
id: O0405
from: [I0752, I0753, I0754, I0755, I0756, F5595, F5603, F5605, F5609, F5611, F5615, O0393, O0395, O0396, O0401, E05343, E05345, E05347, E05351]
keywords: [Qwen3-4B-Instruct-2507, long context, support, repeated label, grouped histogram, logical storage, scatter]
---

# Pooling rectangles changes which sparse encoding minimizes storage

Use the [whole causal support](../../bench/akita-opening-chain/results/qwen3-4b/run106/groups.csv) of the exact long forward runs. These estimates are for the 4096-unit profile unless stated otherwise. The [ledger](../../bench/akita-opening-chain/research/qwen3-4b/scatter_cost.py) checks the 131072 registered labels, covers off-diagonal squares at each scale and keeps the bottom triangles dense. At 8192 positions a four-query block plan charges [5,193,367,200 to 5,231,115,936](../../bench/akita-opening-chain/results/qwen3-4b/scatter/blocks.csv) sites including diagonal triangles. The gap in this interval arises because the earlier measurements do not separate active diagonal blocks.

## Address and cut digits

For the one-record-per-active-site alternative, use eight splits at the highest differing time bits. A sparse record stores two centered 16-bit addresses. For each of the 4695 nonzero pairs, charge a signed 16-bit base entry per digit of an inclusive run endpoint at the worst local capacity. Pooling uses at most 65536 addresses per side and 2²⁸ sites per batch. Count every observed active site as a potential strict record up to the strict capacity. This overcounts any active diagonal site. With the optional [class decomposition](../../bench/akita-opening-chain/results/qwen3-4b/scatter/classes.csv), add a conservative bound for the extra records. Compare unsplit classes and power-of-two radices from 2 up to the mass.

| Positions | Best unpooled upper bound GiB | Radix | Best pooled upper bound GiB | Batches | Length bytes |
|---:|---:|---:|---:|---:|---:|
| 1024 | 2.032 | 64 | 0.670 | 72 | 288 |
| 4096 | 6.705 | 128 | 4.145 | 288 | 1152 |
| 8192 | 13.754 | 128 | 10.368 | 576 | 2304 |
| 16384 | 29.274 | 128 | 24.623 | 1296 | 5184 |

These are [logical list and boundary words](../../bench/akita-opening-chain/results/qwen3-4b/scatter/pooled.csv). The [unpooled layout](../../bench/akita-opening-chain/results/qwen3-4b/scatter/shortlist.csv) would expose 1,175,040 bytes of lengths at 8192 versus 2,304 pooled. The pooled minima here all use the full alphabet. Four bytes per public length count as additional metadata. The bounds exclude dictionary material, count columns, Akita registration and openings, proof bytes, temporary storage and alignment. There is still a full ordinary product over the strict rectangles, a dense weighted treatment of the bottom triangles and up to two reads per sparse record. A list must earn its cost against [O0401](O0401-equal-heaps.md), which regenerates dense values without saving every gap.

## One joint draw

For fixed data and exact counts, [the number of independent comparisons](../../bench/akita-opening-chain/results/qwen3-4b/scatter/guards.csv) changes the degree cap of the shared guard. Use one signed word per count bit. Test every group individually against its genuine count table at the same joint draw. Work widths target just one local ideal-query loss of 2⁻¹²⁰.

| Positions | Grouping | Count MiB | Work bits |
|---:|---|---:|---:|
| 8192 | All | 9 | 28 |
| 8192 | 64 heads | 139.5 | 23 |
| 8192 | One batch each | 3672 | 21 |
| 16384 | All | 9.5 | 30 |
| 16384 | 16 heads | 558 | 23 |
| 16384 | One batch each | 8640 | 21 |

The 30-bit case would miss a zero guard in a full 32-bit nonce space with probability about 1.83 percent under independent uniform trials. Enforce the count totals in the integers. Additional failures, the native system, the random-oracle instantiation and per-request latency are outside this degree calculation.

## Last queries only

The [independent reconstruction](../../bench/akita-opening-chain/research/qwen3-4b/label_chunks.py) takes all 144 stored final queries, one per eighth head, directly from [run 103](../../bench/akita-opening-chain/results/qwen3-4b/run103/rows.tar.xz). For each scale it verifies a permutation of active keys, both labels on each record, two dense weighted projections and contracted reads with random and Boolean endpoint coordinates modulo 2³¹−1. Both mass settings are tested. This smaller prime is an arithmetic control.

After eight splits, the numbers of chunks per active record at 1024, 4096, 8192 and 16384 are [.3223, .2962, .2600 and .2323](../../bench/akita-opening-chain/results/qwen3-4b/scatter/chunks.csv). At 8192 there are 53173 strict records and 13827 chunks. Storing two coefficients and a query address per chunk plus every key costs 94654 short words versus 106346 for two raw addresses alone. Actual reading cost, chunk metadata and cut commitments are additional. These figures cannot be extrapolated to all rows.

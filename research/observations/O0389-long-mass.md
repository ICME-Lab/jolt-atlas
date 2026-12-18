---
id: O0389
from: [I0736, I0737, I0098, I0181, O0387, O0388, E05271, E05274, E05275, F4133, F5520, F5521, F5522, F5523, F5524, F5525, F5526]
keywords: [long context, causal attention, Qwen3-4B-Instruct-2507, H100, capacity, common mass, pivot, flat row, signed trace]
---

# The dense gap table hits the memory limit before the normalization slacks

Use the converted 4B weights of [O0386](O0386-three-claims.md). The [calculation](../../bench/akita-opening-chain/research/qwen3-4b/long_rows.py) checks the current registration digest and the weights and constants against the earlier four-root [envelopes](../../bench/akita-opening-chain/results/qwen3-4b/registration.json). The executable still has 1024 slots. All longer shapes here are operation and address counts. No long proof is timed.

## Scaling

P counts prompt IDs with template, R includes the last supplied prediction, T=P+R−1. At fixed R=1001 the prompt lengths in the first three rows are 24, 3096 and 7192. Generating the supplied strings is outside the transaction. The [shape table](../../bench/akita-opening-chain/results/qwen3-4b/length/shapes.csv) uses the raw array sizes in [Trace](../../qwen3-4b-proof/device/core.cuh) with a fixed edge allocation, before allocator alignment. The fourth column includes the third. The last column is a separate hypothetical packing of only the live 17-bit gaps, with no padding.

| T | Causal pairs | Full gap GiB | Trace GiB | Packed gaps GiB |
|---:|---:|---:|---:|---:|
| 1024 | 604569600 | 4.5 | 11.89 | 1.20 |
| 4096 | 9666035712 | 72 | 101.54 | 19.13 |
| 8192 | 38659424256 | 288 | 347.07 | 76.51 |
| 16384 | 154628259840 | 1152 | 1270.13 | 306.02 |

There are 1152 heads across layers. Dense gaps occupy 4608T² bytes. At 8192 even ideal 17-bit packing and the 8 GiB model alone exceed the 81559 MiB available on the measured card. Dropping every retained gap still leaves 59.07 GiB of trace at 8192, excluding the model, signed commitment input and tree storage. A bounded design has to address the linear live set too.

The body has 36·2560·39424·T multiply-adds. The two dense attention products execute 2·128·1152·T². Only 128·1152·T·(T+1) contribute to the causal result. The physical head currently multiplies twice over 152064 padded rows per slot. An adaptation can target only the R active rows for the scoring work. Full attention plus Gate has 350208·T+576·T·(T+1) real weighted sites, a factor 11.52 at 4096 and 43.12 at 8192. Prover time also includes fixed work such as the registered model opening, linear work and tree padding. These factors do not predict whole TPS.

At 8192 the diagonal and lower rectangles of eight 1024-row panels give 36 causal tiles. One eight-limb gap histogram per tile occupies 72 MiB, 128 MiB after padding the tile count to 64. Copying the entire mixed dictionary per tile would take 4.5 GiB before padding. This comparison omits the Gate partition and any extra product trees. A 4096-row ordinary 16-bit-word histogram already counts 6436159488 sites, so the original 32-bit count format needs partitioning or a new multiplicity bound. Fixed array sizes, signed indices, RoPE registration, gap coverage, catalogs, proof layout, reader cost and soundness accounting must all be revisited.

## Threshold and quality

For the [pinned table](../../bench/akita-opening-chain/results/qwen3-4b/length/tight.csv), one copy each of gaps 94 and 5798 and n−2 copies of gap 17230 give total 4096 and preceding total 4096+n+2. This attains the F4132 bound and exhausts a 16-bit preceding slack at n=65534. This is an integer construction without a model reachability claim.

Raising the total to 32768 and using factor 8 keeps the output scale 2^18. The [candidate table](../../bench/akita-opening-chain/results/qwen3-4b/length/mass.csv) satisfies the F5520 hypothesis at price 1916 and has maximum step 18. The unscaled O absolute envelope is 7412741221908480, below 2^53. Doubling the new mass again would need another exactness argument. Labels up to 32769 require unsigned storage or a new representation. The table, compressed label runs, model pin, proof equations and reader would change.

[Flat rows](../../bench/akita-opening-chain/results/qwen3-4b/length/flat.csv) compare assigned probabilities with the uniform distribution. For 4097 keys, current mass and diagonal fill have total variation 0.999756. With 32768 units it is 0.124756. At the larger mass, a passing prefix and one partial pivot lower this to 0.000244. For 8192 equal keys at 4096 units even the prefix has distance 0.5. With 32768 units it is zero on that row. At 32768 units and two keys the jump is nine and the weights are 16387 and 16381. The unit-jump analysis applies from eighteen equal keys. This diagnostic cannot establish actual inference quality. The private pivot and prefix checks remain open.

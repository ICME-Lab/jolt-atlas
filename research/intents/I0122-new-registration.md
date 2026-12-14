---
id: I0122
from: [I0001, I0103, I0111, I0112, I0113, I0114, I0115, I0118, I0119, I0120, I0121, F0370, F0380, F0381, F0393, F0440, F0444, F0448]
keywords: [Akita registration, coefficient packing, subring embedding, opening width, paired accumulation, Metal]
---

# How does registration matched to digit width affect actual Akita openings and proofs?

[I0121](I0121-opening-basis.md) showed that widening opening digits requires changing registration. Keep the model’s Q10 values, inference and 6 online signed 3-bit tables unchanged. Under the new configuration the verifier independently checks weight registration, the distributed fingerprint and opening order.

Follow [official coefficient packing](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/field-ring-reduction.md#subring-coefficient-packing-shorter-partials) and [physical shifts](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/root-fold-ring-switch.md). In the standalone 4-bit plan the digit inner ring has degree 256 with 2,048 positions per block, 32 blocks and opening width 256. Coefficient stride is 2 for the degree-128 subring. This lets us directly reuse the 4,096 extension-field values remaining after the low axis and the next 11 axes. With two simultaneous requests the first digit group has stride 8 and 512 positions, leaving the same number of values.

There are 31 shifts of ±1 per block, 6 tables and 32 blocks. The maximum signed 3-bit magnitude of 4 bounds every partial sum by 6×32×31×4=23,808. Paired addition satisfies the conditions of [I0114](I0114-packed-response.md). Check all coefficients and partial evaluations against standard responses.

## Layouts used

[Lean F0452–F0457](../Akita/WideResponse.lean) examine narrow addition and physical layout. Even with 32 blocks, provided there are 31 shifts of magnitude 1 each, paired addition in radix 65536 keeps intermediate magnitudes at most 1,560,304,896. Adding 32,768 for extraction still fits signed 32 bits. Allowing the absolute coefficient sum of up to 53 used in a degree-64 subring under the same conditions can let the lower digit corrupt the upper one.

|Fixed width|Standalone digit layout|Joint left|Joint right|
|---|---|---|---|
|3|1024×1024×16|1024×1024×16|512×2048×16|
|4|256×2048×32|1024×512×32|256×2048×32|
|5|512×2048×16|1024×512×32|1024×1024×16|
|6|256×2048×32|1024×1024×16|1024×1024×16|

Entries give inner ring degree × positions × blocks. Weights always use 2048×1024×8. Both methods changing only later nonterminal stages retain the original 3-bit layout. Moving to 32 blocks halves output but leaves unchanged the original digit count read and total inputs requiring 31 shifts each. Before GPU execution we checked table count and dimensions, shift positions and magnitudes.

## Proving and verification

We prepared the [breakdown of all 24 proofs](../../bench/akita-opening-chain/results/qwen3-fold/width-sizes.csv) by checking evaluations and partial evaluations against the standard implementation. For each of 6 configurations we prepared 4 cases covering 2 standalone requests and both sides of the joint pair. Independent checks included preregistration and the catalog. Each verifier received only its own verification files, without weights, witnesses or the other request. A separate build containing the original Akita verifier confirmed acceptance. All 120 attempts specifying one of the other 5 configurations incorrectly failed at registration.

|Method|Standalone body B Japanese / English|Joint body B per side|Japanese proof ms|English proof ms|Joint proof ms|Peak for 2 standalone requests B|Joint peak B|
|---|---:|---:|---:|---:|---:|---:|---:|
|3|83,970 / 83,960|85,317|1550.345|1447.806|2282.603|1,604,678,688|1,724,699,904|
|Later stages 5|84,892 / 84,903|86,208|1575.097|1463.831|2303.088|1,607,480,352|1,723,176,352|
|Later stages 6|81,728 / 81,685|83,062|1552.312|1437.985|2282.249|1,606,448,160|1,723,815,072|
|4|88,370 / 88,363|89,818|1850.981|1743.182|2483.905|1,784,649,056|1,899,689,760|
|5|95,032 / 95,065|96,552|2053.196|1950.529|2622.322|2,005,276,480|2,092,382,144|
|6|89,082 / 89,118|91,479|2396.166|2293.086|2949.061|2,174,933,056|2,346,752,352|

These are the opening entries in the [phase results](../../bench/akita-opening-chain/results/qwen3-fold/width-times.csv). We used an Apple M3 Pro with 4 threads, Akita host processing and Metal. Each column per method reports the median of 6 runs. Each method appeared once in each execution position, with standalone and joint sets running first equally often. One process handled standalone Japanese then English and another handled both jointly. Timings exclude weight loading and registration recomputation, both included in memory figures. Each request runs from reading stored digits and inputs through writing to disk. Joint runs also write public auxiliary values into each verification directory. We exclude inference, trace generation and independent verification. During comparison we disabled detailed opening logs and redundant standard computations. The reported peak footprint covers the entire process and cannot be interpreted as dedicated GPU memory.

At 3 bits, comparing summed standalone times against joint time per trial gives a median reduction of 23.97%. Joint proof bodies delivered per side grow by 1,347 or 1,357 bytes. In every configuration the body requires additional intermediate values of 9,059,096 bytes for Japanese and 9,411,176 bytes for English, with no hiding.

With fixed 6-bit width the Japanese opening increased from 557.443 to 1,275.125 ms and input processing, digit commitment and related work from 176.839 to 305.537 ms. Fewer root coefficients alone cannot predict speed or peak memory. Using 6 bits in later stages reduced body size at roughly unchanged time without recommitting weights. This difference cannot establish which is faster. Use the original 3-bit configuration as the baseline for long sequences.

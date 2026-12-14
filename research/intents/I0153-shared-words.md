---
id: I0153
from: [I0001, I0096, I0103, I0105, I0129, I0141, I0147, I0150, I0151, I0152, F0624, F0626, F0632, O0014, O0015, O0016]
keywords: [Akita, signed blocks, shared buffers, lifetime, allocation, retained projection, peak memory, Qwen3-0.6B]
---

# Can all readers use the same signed attention words?

[O0014](../observations/O0014-attention-cost.md) records the memory increase when attention is proved. A smaller wire encoding [did not demonstrate a smaller peak](../observations/O0015-interval-transport.md). The proof needs 28(120+T/16)128T signed 16-bit coefficients. The prover uses them to answer the two model reads and reduce attention. The Akita backend needs exactly the same low words for commitment and opening. It currently gets a new owned copy of every group of four consecutive planes. At T=1,024 each of the two copies contains 1,350,565,888 bytes.

## Identity of the two reads

For layer l, plane h, time i and channel c, the model reader takes word (hT+i)128+c from the layer and adds the sparse high correction at that address. The signed Akita source reads polynomial ⌊h/4⌋ and coefficient ((h mod 4)T+i)128+c in the same layer, with no high correction. The two low-word addresses coincide by Euclidean division. The separate affine high correction in the terminal equation must stay unchanged. In particular the signed word for U is offset by 32768.

[The prior resident implementation](I0105-shared-source.md) shares immutable backing storage for weights. The [upstream interface](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-cpu-backend/src/lib.rs#L39-L67) can retain a source whose opening views borrow signed blocks. The [owned source](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-cpu-backend/src/sources/signed_blocks/owned.rs) describes the layout and centered reach. Restrict the test to full four-plane chunks in the three pinned plans. Use [exclusive access](https://doc.rust-lang.org/std/sync/struct.Arc.html#method.get_mut) only while generating a layer. Both readers can then keep the same allocation until the last opening. Use Akita's signed commitment and opening kernels without changing the source contract or the verifier.

## Check the peak, including work elsewhere

Compare identical proof bytes and the same model, panels and process settings as [I0152](I0152-tree-endpoints.md). Distinguish the exact repeated payload from the process peak. In a separate comparison turn off [retained projections](I0141-hold.md). Their previous role was to avoid replaying a large part of inference. After I0150 the prover already holds the rounded attention outputs and normalized residuals. Reading these tables again has a different cost from replaying inference. Check wall time as well as peak memory and include the proof's own repetitions.

## Outcome

The [shared slices](../../bench/akita-opening-chain/research/qwen-fold/qa_source.rs) remove one entire copy of the low words. [O0017](../observations/O0017-shared-memory.md) separates this exact storage change from peak footprint and from the effect of retaining the projection cache. Keep the latter enabled in matched comparisons. The [reproduction notes](../../bench/akita-opening-chain/research/causal/README.md#repeat-an-endpoint-or-storage-comparison) include both controls.

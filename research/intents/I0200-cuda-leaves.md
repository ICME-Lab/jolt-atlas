---
id: I0200
from: [I0001, I0033, I0104, I0106, I0107, I0138, I0152, I0154, I0164, I0178, I0186, I0192, I0194, I0195, I0196, I0198, I0199, F0723, F0733, F0734, F1221, F1233, F1281, F1285, F1299, F1302, F1303, O0006, O0051, O0052]
keywords: [CUDA, product tree, Akita, Spongefish, Keccak, transcript, GKR, graph replay, Fiat-Shamir, small rounds, synchronization, proof bytes]
---

# Can one GPU produce the complete last scalar level in the original message order?

[O0052](../observations/O0052-short-rebuild.md) measures large arrays, but the rest of the reduction consumes progressively smaller tables and produces a long serial chain of challenges. [Sable §§9.4–9.5](https://arxiv.org/pdf/2611.14083#page=33) uses an on-device transcript and replays a CUDA graph. [The GKR hardware study](https://arxiv.org/pdf/2612.11503#page=6) consumes a table when it is written. The earlier [Qwen layer](../../cuda/qwen/attention-proof.cu) already uses Akita's warp duplex. Reuse that code with the pinned [Akita stream](../../bench/akita-opening-chain/research/qwen-fold/main.rs) and the [weighted scalar equations](../../bench/akita-opening-chain/research/attention/endpoints.inc).

## Start and end at an existing boundary

Use a synthetic public instance with 2ⁿ words and one, two or four aligned shifts. Start after fixing the n−1 old coordinates and the two previous endpoints. Bind the instance in an ordinary Akita standalone session. The initial claim is a Boolean average. Check it on a separate reader from the regenerated words. Send the same leading coefficient, n−2 difference and leading pairs, and final two children as [descend](../../bench/akita-opening-chain/research/qwen-fold/residual.rs). Each group is followed by its own draw, including the final child interpolation. The payload has 2n−1 extension elements and there are n ordered draws. No transcript batching, omission of child values or new field is assumed.

Use one three-round integer grid, or a two-round control with an extra message pass. Recover each message only from its permitted information, even if several are computed in one kernel. Consume the fourth message without a stored table in the first variant. On the remaining suffix reduce the selected endpoint and curvature after each fold, then draw again. Once the remaining data fit in a CUDA thread block, compare staging in shared memory with retaining the same device-wide program. Check whether [CUDA graph replay](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html) changes the result for small versus large arrays.

## Trust boundary

An independent CPU verifier should invoke the unmodified reduction, reject malformed transcripts, consume exactly the required bytes and derive the same final coordinate and claim as the GPU. A direct evaluation of the original two columns should match both children and a changed external statement should fail. Compare emitted bytes with the ordinary CPU prover on tractable cases. Independent verification matters more than the isolated kernel result. This fixture uses explicit public synthetic words to establish both ends. The model's Akita commitments, earlier product levels, hidden trace and other reductions remain separate obligations.

## Result

[F1309–F1315](../Akita/DeviceLevel.lean) prove the honest ordered recurrence and replay with any deterministic, message-dependent state machine. [O0055](../observations/O0055-device-level.md) records byte equality across all tested schedules and the independent checks. The [timing method](../../bench/akita-opening-chain/research/cuda-leaves/README.md) does not charge previous-level expansion or initialization of the old address. [I0201](I0201-direct-edges.md) studies a distinct wire format for internal levels.

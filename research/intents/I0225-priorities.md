---
id: I0225
from: [I0001, I0004, I0005, I0008, I0009, I0016, I0017, I0026, I0027, I0030, I0031, I0038, I0039, I0103, I0111, I0120, O0035, O0045, O0062, O0072, O0075, O0077, O0078, E01903, E01907]
keywords: [FlashProve, Akita, MoE, fixed model, research priorities, independent verification, proving cost, peak memory]
---

# Which investigation would most change the answer to I0001?

One experiment should bring together three properties that exist in separate results. Fix the same integer function and inputs, authenticate all required polynomials with Akita and deliver a proof verifiable per request. Then compare elapsed time and both memory peaks under matched conditions. A conversion table, public recomputation or different degree of batching can move cost across that boundary. Count it wherever it lands. Keep separate records of what the client must trust, learn and do.

| Evidence | What changed | Missing comparison |
|---|---|---|
| [Q10](../observations/O0072-direct-bins.md) and [restoration](../observations/O0075-paired-memory.md) | One full 1,001-prediction request can use a 305,381-byte packet. Checkpoint restoration kept the public bytes and reached a median 8.03 GB host peak. | This causal Qwen model has different weights and integer semantics. Another packet saving alone has little bearing on matched speed. |
| [Two-client MoE](../observations/O0077-roomy-pair.md) and [H100](../observations/O0078-roomy-h100.md) | One model read served both recipients. One four-thread configuration took 11.62 s against 12.14 s for 16 small requests. Host memory rose by 41%. | The public products dominate the packet. The four experts, repeated requests and CPU quota do not price a large model. The embedding comes from the public seed. |
| [120 held-out requests](../../bench/akita-opening-chain/results/omega/unseen/metrics.json) | The same large integer workload has measured native and Ω-only controls at 142.49 and 141.17 positions/s after startup. | The model and intermediate commitments still use FlashProve. Replacing Ω alone cannot price their replacement. |

## Reordering the [original proposals](../../bench/akita-opening-chain/akita-ideas.md)

| Candidates | Reason to move or keep them | Next decision |
|---|---|---|
| 3, 13, 16 | The small result elevates sharing. A common point with different local residuals actually works. [Grouping](../observations/O0045-combined-opening.md) saves proof overhead. | Count model touches, distinct projected entries, recipient reads and root work if the tile index is also reduced. Reject designs requiring a peer's input. |
| 1, 2, 4, 17, 18, 24 | Full registration changes the memory question. One packed 13-bit copy already exceeds the large control's host and device peaks combined. [Fresh randomness](I0039-after-response.md) limits what can be discarded. | Price regeneration from the exact compressed source across challenge boundaries. Test alignment of the first model contraction and partial evaluations before investing in transport. |
| 10, 12 | Routed weights dominate at scale. One selection per token still permits all experts in a batch. | Give bounds for support per layer and for its union. Distinguish unselected arithmetic from a PCS that reads every committed coefficient. Demand actual routes before claiming average savings. |
| 5, 11, 14, 21, 22 | The public products saved computation in the small case. They scale with positions, layers and width. | Price their live set and delivery. Reuse the Q10 reductions where public recomputation becomes material. Check the separate embedding and fixed integer bounds. |
| 7, 8, 9, 15, 29–33 | The earlier priority on shared sumcheck can now be tested against [actual openings](I0120-opening.md). One linear projection does not supply a fresh sparse response. | Use the planner's dimensions to identify the scan a new relation would remove and which state survives it. Revisit the subring or order if that dominates. |
| 6, 20, 23 | A short folded response alone does not certify every source integer or per-operation rounding. Changing the field affects the entire comparison. | Reopen when a specific bound or field cost obstructs the matched path. |
| 25–28 | These apply throughout. The [price audit](../observations/O0062-opening-prices.md) rules out inferring a global security level from individual challenges. | State which errors are fixed before each draw. Account for binding, the arithmetic reduction, extraction and repeated attempts separately. Test local rejection with peers chosen adaptively. |
| 19 | More devices change the resource comparison. | Keep single-device measurements primary while they can test the proposed mechanism. |

Start with the fixed model. Maverick is an existing measured stress case, not a new requirement. A useful negative result would rule out a representation, order or batching strategy before spending time on kernels. A useful positive result needs an independently checked reduction and a cost that can be tested without assigning zero cost to the rest of inference. Revisit this ranking if the model path fits and the trace, registration or verification dominates.

---
id: I0222
from: [I0001, I0140, I0166, I0167, I0170, I0202, I0205, I0207, I0211, I0212, I0215, I0218, I0219, F0534, F0615, F0945, F0946, F1445, F1448, F1455, F1463, F1465, F1491, F1493, F1495, O0060, O0065, O0068, O0070, O0071]
keywords: [Fiat-Shamir, duplex sponge, contiguous challenges, affine batch, conditional counting, sumcheck, work schedule, query budget]
---

# How should one price a whole run of consecutive challenges?

[O0071](../observations/O0071-two-point-request.md) records 4,898 calls and 4,776 maximal runs at local target 120. [Akita context records](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-transcript/src/proof_stream.rs#L736-L759) are diagnostic. [Jolt](https://github.com/a16z/jolt/blob/25d87ba68bde9f4a85ac986f5487b2e7b7db2699/crates/jolt-transcript/src/transcript.rs#L208-L266) decodes separately requested byte ranges. [Spongefish](https://github.com/arkworks-rs/spongefish/blob/666957d16aeea068aed04d28af4b1e1f7e8a04a4/spongefish/src/duplex_sponge.rs#L258-L281) continues from the current squeeze position. A positive work nonce starts a new absorb. [Zero-bit work](https://github.com/a16z/jolt/blob/25d87ba68bde9f4a85ac986f5487b2e7b7db2699/crates/jolt-transcript/src/prover.rs#L147-L157) leaves the state alone.

Treat a maximal run after an absorb as one ideal vector response, while keeping the codec allowance on each of the actual calls. This is a sensitivity calculation. The permutation, oracle simulation, work binding, extraction and all later claims require separate arguments. Price an observed guarded packet using its actual nonce boundaries. For a prospective schedule first remove the application nonces, then price the whole vectors and put any work before each vector. Do both the additive calculation and a calculation that selects one surviving error before a run.

## Three large vectors

- [Entry](I0219-entry-prices.md) covers four calls. The short-tag bound is 31 if the fixed-error hypothesis holds.
- The [four selected-key reads](../../bench/akita-opening-chain/research/qwen-fold/qa_selected.inc), source stamp and two outputs per layer are all fixed when the last projection begins at 9200/5. With the banded layout, [model](../../bench/akita-opening-chain/research/qwen-fold/qa_reads.rs) uses the next 57 coordinates only linearly on the true tables. Can these 30 calls be charged at one unit for all 61 coefficients?
- The residual run starts at the last scalar sibling coordinate of the count forest. It includes the 39 short counter coordinates, a state stamp coefficient, 57 groups of four stage weights and 18 time coordinates. Endpoints are fixed. A false count terminal can vanish on the line joining the two children. The remaining [bitness and total errors](../../bench/akita-opening-chain/research/split-checks/split.patch) use disjoint tags. Bit errors use the 8-axis row weights, scalar errors are constant along that row. If a bit error is fixed nonzero, condition on the sibling and every other independent input, then charge 5 + 8. If only scalar errors remain in the counter part, try 1 + 5. In the [state part](../../bench/akita-opening-chain/research/qwen-fold/residual.rs), the scale row coefficient multiplies a 6-axis [time projection](../../bench/akita-opening-chain/research/qwen-fold/reciprocals.inc), while the other coefficients remain affine. Can one charge 6 + 1 for the state part even in the presence of arbitrary counter contributions?

A fixed nonzero error from either independent part suffices. Other contributions must be additive offsets independent of the selected variables. Substitution of true future values is essential, since a later false slot claim can repair the scalar at the cost of a new obligation. Check that a common variable in the two parts could invalidate this argument. Keep the other short runs additive.

[O0073](../observations/O0073-challenge-runs.md) compares the recorded and prospective schedules under [F1518–F1530](../Akita/ChallengeRuns.lean).

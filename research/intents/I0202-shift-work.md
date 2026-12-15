---
id: I0202
from: [I0001, I0107, I0130, I0179, I0180, I0181, I0194, I0195, I0201, F0311, F0534, F1035, F1036, F1038, F1069, F1226, F1228, F1243, F1244]
keywords: [soundness, Fiat-Shamir, grinding, proof of work, Akita, round by round soundness, lookup, cost frontier, CUDA]
---

# Can the highest-degree comparisons pay for stronger security without a second tree?

The floor is 100 bits. Compare 104, 108, 112, 116, 120, 124 and 128 bits as well. Keep the field, inference semantics and commitments unchanged for the first comparison. Distinguish a single interactive execution, a bound per fresh random-oracle query, and a bound after many adaptive queries. The [fixed-comparison maximum](I0179-comparison-risk.md) cannot be applied automatically to all transcript queries. A local error bound says nothing about a later unpriced round.

[FlashProve's proof of work](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/lean/SOUNDNESS-PROOF-MAP.md#L375-L385) samples a challenge and independent check bits for each priced query. [Akita's security model](https://layerzero-labs.github.io/akita/how/security.html) separates field queries, fold calls and SIS. The [analysis of non-interactive FRI](https://eprint.iacr.org/2024/1161) is another example of local pricing. Reuse the Akita and Jolt grinding format. Its work word and field challenges must be bound to the same fixed prefix and nonce. No assumption of a verifier checking that a nonce is the first hit is needed. Reject invalid work and tie the selected price to the statement.

For a site losing at most d of q field units, test the smallest nonnegative w with d·2ᵇ ≤ q·2ʷ. Count the bad answers with the new work word. Identify the fresh queries where that site can actually change a false statement into a true one. Give a counterexample to putting work only at the end. Compare with independent repeated product evaluations on the same bound inputs and with precommitted chunks. Reject a conclusion about the whole proof from these local results.

Trace the early attention, residual, high-word and late lookup draws through the actual reader. Separate draws that share a single query, crossings with new prover messages and the different invalid-key and legitimate-key cases. Measure CUDA work for the resulting prices with sequential nonce choices identical to the stock CPU verifier, including search variability and the cost of a complete smallest-nonce search. Charge the reader, extra bytes and any synchronization between GPU and host.

## Conditional arithmetic

[F1332–F1343](../Akita/ShiftWork.lean) use the true order (2⁶⁴−59)². If a query with a fixed prefix has at most d exceptional field units and independent uniform work bits, a w-bit nonce check makes its exceptional fraction at most d/(q·2ʷ) per fresh attempt. The check does not change that fraction conditioned on an already successful work word. For a total of H fresh ideal queries with the same bound the numerator can grow by H. These facts do not by themselves identify queries of a real sponge, prove extraction or establish the security of the whole inference.

The [initial binding](../../bench/akita-opening-chain/research/qwen-fold/residual.rs) covers both public sides before the attention checks. Under common extraction, four attention checks, the residual and the quarter slots can all use a single six-coordinate vector. A fixed false polynomial is enough for F1342. All products must still pass individually. Use another work word for the late offset and pole after the table commitment and weighted result are fixed. F1343 is conditional on the live-error hypothesis of F1053. Earlier cancellation during the read projection remains a separate event.

Under these conditions the three large losses start at 100 bits at full height. The 2²⁴ quarter slots start at 103, the live projection bound of 28 at 123 and a single quadratic round at 126. At a target of 120 bits a separate-work design uses three 20-bit guards and one 17-bit guard. The joint design uses two 20-bit guards. The untruncated geometric expectations are 3,276,800 and 2,097,152 attempts. Six field elements take 112 codec bytes with rejection slack. Together with the 8-byte work word they fit the 136-byte rate. The late pair uses its original two challenge groups. Do not reuse a guard to price an independent later statement.

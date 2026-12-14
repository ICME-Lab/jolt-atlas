---
id: O0009
from: []
keywords: [FlashProve, accepted-proof, PCS, shared table, owner reference, attention, qa]
---

# Readers of shared tables used the owner's references in an actual FlashProve verification

This investigation predates the research graph. In the verification trace of FlashProve's public accepted-proof example with the original PCS, the 5 segments occur in order G₀, A₀, G₁, A₁, H. G handles layers, A attention and H the output head. A₀ referenced G₀'s M6 and G₁ referenced G₀'s M7. A₁ referenced G₁'s M6 and H referenced G₁'s M7. A total of 6,344 claims yielded 5 equations with 73 terms.

See the [verifier trace](../../bench/akita-opening-chain/results/model-bridge.log) and [cross-check of actual references](../../bench/akita-opening-chain/results/native-sources.log). FlashProve verified the public example. The Akita test at the end was a separate experiment on synthetic matrices.

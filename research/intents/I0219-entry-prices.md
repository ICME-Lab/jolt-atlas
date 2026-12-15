---
id: I0219
from: [I0001, I0081, I0130, I0139, I0140, I0155, I0191, I0205, I0207, I0211, I0212, I0215, I0218, F0171, F0173, F0534, F0614, F0615, F0620, F0623, F0751, F0976, F1455, F1459, F1460, F1463, O0068]
keywords: [multilinear restriction, shared challenges, time point, digit point, tensor tags, fixed completion, Fiat-Shamir, sumcheck]
---

# What losses suffice for the shared time and digit draws?

[The reader ledger](../../bench/akita-opening-chain/results/round-prices/roles.csv) retains two 32-unit reserves. Revisit the [shared row argument](I0140-entry.md) for the current full vocabulary and committed first state. Distinguish the conservative cost of two separate challenge calls from that of one contiguous response. Consecutive context records need not correspond to separate oracle queries. See [the Akita transcript](https://layerzero-labs.github.io/akita/how/transcript.html), [Jolt's work schedule](https://jolt.a16zcrypto.com/how/fiat-shamir.html) and [Thaler's polynomial identity and sumcheck analyses](https://people.cs.georgetown.edu/jthaler/ProofsArgsAndZK.pdf).

## Fix one discrepancy

For the p1001 prefix the [model entry](../../bench/akita-opening-chain/research/qwen-fold/response.rs) uses the row point of the embedding sumcheck, ten time bits, 24 digit bits and a fresh vector of tags. Group all terms that use the same tag before selecting an error. For example, the two output halves are one matrix equation. Evaluate this difference on the actual candidate, even if the claimant later sends a different state stamp or attention total. A false replacement has to remain an obligation in a subsequent check.

A matrix tag selects an error on a row and a time. A digit tag selects a range error on 24 bits. Gate tests use the low 18 of those bits. Winner, embedding and padding tags can carry scalars. Hold a Boolean completion at which the chosen discrepancy is nonzero. On a block of coordinates, losing all nonzero completions implies vanishing at this one. What if the first error is a dishonest row sumcheck message instead? How should the accounting change if we must preserve every error separately?

## Match the transcript

Charge the final embedding quadratic together with the time, digit and model tags if there is no intervening absorb. Consider both independent tags and [four-way tags with one unused address](I0211-counter-mixer.md). Compare with charging each draw separately. Check the actual reader order and the two later stamp claims, and give a control where choosing a source after the draw invalidates the argument. Retain separate terms for false continuations, extraction and the random oracle model.

## Result

[F1483–F1496](../Akita/EntryPrices.lean) give the two bounds for a fixed source and an explicit counterexample for late choice. Treat the final row draw as a coordinate of the time-dependent column when a matrix discrepancy is the surviving cause. A false quadratic at that same boundary has a separate degree-two alternative. A single failure selected before this response suffices, so take the maximum of 11, 2 and 24, then charge the tag cost. The projection must carry the chosen error even in the presence of every other term with that tag. F1495 passes any repair by the two later stamps to a new obligation. [O0070](../observations/O0070-entry-prices.md) tests the layout and prices the two transcript interpretations.

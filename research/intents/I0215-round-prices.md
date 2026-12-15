---
id: I0215
from: [I0001, I0081, I0130, I0155, I0166, I0170, I0191, I0195, I0202, I0205, I0207, I0211, I0212, F0176, F0534, F0870, F0871, F0874, F0945, F1381, F1403, F1455, O0062, O0065, O0066]
keywords: [sumcheck, prover messages, variable degree, conditional soundness, reused challenges, typed transcript, adaptive claims]
---

# What replaces the fallback prices on the remaining 260 calls?

The [original ledger](../../bench/akita-opening-chain/results/guard-budget/application.csv) deliberately used the greater of 32 and the draw length where it lacked a derivation. Reconcile the [actual contexts](../../bench/akita-opening-chain/results/score-options/contexts.csv.xz) with every call. Isolate the checks for which the message specifies a univariate polynomial. Use the ordinary [sumcheck condition](https://people.cs.georgetown.edu/jthaler/ProofsArgsAndZK.pdf) at fixed prior messages. For degree d the reader reconstructs the missing endpoint from the previous claim and interpolates d+1 values. Check that the honest polynomial obeys the same degree limit, and that the transmitted message fixes the claimed polynomial before the draw. Reconcile the degree-nine nested projection in its executed order.

If a challenge drives several obligations, distinguish two events. A transition which repairs all previously wrong obligations must repair one selected before the challenge. The cost is bounded by that one degree. A transition which must preserve each individual discrepancy needs the union of the exceptional values unless there is a stronger argument. Explicitly allow the output claims sent after the challenge to be arbitrary. A false output must transfer to a later check or it invalidates the price.

Use the remaining vector calls for affine combinations, independently tagged bits, tensor tags, parity, selective coordinate projections and missing-address checks. Reconcile correspondence with the [terminal conditions](I0205-bin-checkpoint.md). Do not infer independence from distinct numerical identifiers, and do not infer a bound from a number of transmitted or sampled words. Keep conditional transitions, unresolved semantic invariants and whole-proof security separate.

## Result

[F1458–F1467](../Akita/RoundPrices.lean) prove the compressed transition, separate simultaneous repair from preservation, transfer an adaptive scalar claim to one of two checks and combine varying response spaces under per-prefix bounds. [O0068](../observations/O0068-round-prices.md) accounts for the reader's observed order. The [axiom list](../../bench/akita-opening-chain/results/round-prices/axioms.log) covers all ten statements.

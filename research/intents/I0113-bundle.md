---
id: I0113
from: [I0001, I0017, I0103, I0104, I0105, I0106, I0111, I0112, F0301, F0356, F0362, F0367, F0378]
keywords: [batch opening, independent verification, shared row reduction, Akita groups, client paths]
---

# Can three groups open two requests while retaining independent verification per request?

[I0106](I0106-pair.md) shared row reduction and opening across two requests, building on [Zhang et al.’s per-verifier paths](https://www.usenix.org/system/files/sec22-zhang-jiaheng.pdf#page=10) and [FlashProve’s weight sharing](https://assets.claude.com/8e1d181a83015078581c92d896757041713f0160.pdf#page=14). Combined with [Jolt’s column opening at a common point](https://jolt.a16zcrypto.com/how/akita.html), we test whether 36 weight columns at a shared point and 7 digit columns per request at distinct points suffice.

Commit to all columns first, then share only the 10 input row coordinates and first 14 main check coordinates. In particular, determine coefficients for the 3 down tiles in each layer separately per request. After receiving the 10th column coordinate, discard only the last of each layer’s 16 tiles. [F0362 and F0364](../Akita/Columns.lean) give conditions for applying the same map to coefficients and weights. Bind each request’s 84 replacement values before determining the remaining 4 tile coordinates. This order allows separate checks of both equations even when the requests assign different coefficients to the same weights.

One commitment covers evaluations of 7 tables at one point. The other party’s 7 values and 10 trailing coordinates remain necessary. A verifier who receives only the other party’s path for that side should be able to verify inference on their own input. Public auditing of all requests and hiding are separate questions. We also test verification from both sides with reversed public order and identical contents.

## Checks on two actual requests

The common weight point uses 10 row axes, 10 column axes and 4 tile axes. We reuse [F0301](../Akita/Clients.lean) to recover points and values in natural order. Arrange both parties’ values in public order before permuting coordinates to match the Akita catalog. The left digit group uses 3 packing and 10 position axes, the right group 1 and 12 respectively. Both can reuse the middle 13 axes. Because the catalog distinguishes left and right, swapping contents requires assigning slots first and rerunning.

|Same Japanese and English requests|Two separate openings of 2 groups each|One shared opening of 3 groups|
|---|---:|---:|
|Calls each to weight row reduction, weight response and Akita opening|2|1|
|Root output coefficients|79,347,712|45,721,600|
|Extension-field elements in partial evaluations|88,064|65,536|
|Proof body stored without duplication B|167,634|94,683|
|Total proof bodies delivered to both parties B|167,634|170,230|
|Total public auxiliary values B|18,470,272|18,470,272|

In the [byte breakdown](../../bench/akita-opening-chain/results/qwen3-fold/bundle.csv) the shared opening takes 75,035 B and both digit commitments total 512 B. Each party needs its own 8,496 B reduction plus 1,072 B for the other party’s 25 summaries, 10 trailing coordinates and 7 values. Each user’s proof body takes 85,115 B. Model constants, registration, catalog and public inputs count separately. Storage savings need not reduce delivery volume.

The union of tiles referenced by the Japanese and English inputs contained 13 tiles. We performed GPU row reduction once on the remaining 556 tiles and shared weights across 14 reduction rounds. We checked every coordinate of 50 partial evaluations and every coordinate of the shared GPU weight Fold against standard Akita computation. Digit reduction ran separately per request. Each file still matched after changing row splitting and expansion timing and regenerating with standard Fold.

Each verifier in the [distribution example](../../bench/akita-opening-chain/results/qwen3-fold/bundle.tar.xz) accepted using only 9 files. They rejected 180 changes on the left and 179 on the right, covering position, the other party’s summaries, both parties’ commitments, trailing points, evaluations, individual tokens, lengths and more. We also verified separate proofs with English first and with Japanese on both sides. Including the original order, swapping verification paths with the other party failed in all 6 cases. Attempts to regenerate from an input with an incorrect embedding or a short peer input failed before producing an opening.

Synchronizing both requests until a computation finishes retains waiting costs and the temporary cost of holding digit tables simultaneously. The mathematical condition of evaluation at a common point is distinct from the operational question of simultaneous arrivals. As in [I0106](I0106-pair.md), individual verification provides no security proof for system-wide noninteractive conversion or hiding.

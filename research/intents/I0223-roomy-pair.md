---
id: I0223
from: [I0001, I0106, I0113, I0120, I0142, F0299, F0302, F0303, F0636, F0643, O0074]
keywords: [FlashProve, independently verifiable requests, routed MoE, common random tape, shared weight opening, Akita, gap columns]
---

# Can a pair of independent MoE responses share all eighteen challenges and one opening?

[O0074](../observations/O0074-roomy-intervals.md) motivates returning to the two requests with identical reference arithmetic. Keep the same registered matrix and public intermediates as [I0142](I0142-roomy.md). Each client must be able to verify their own 64-position statement from their input, output and local products. Each recomputes routing and sends no trust to the other client. Use the [common challenge approach of Zhang et al.](https://www.usenix.org/system/files/sec22-zhang-jiaheng.pdf#page=10) and [Akita's opening layout](https://layerzero-labs.github.io/akita/how/proving/opening-points-layout.html). Here the clients have equal shapes, including the cases with one and 64 predictions.

## Separate residuals at common points

For each slot independently pad the eleven octal digits of each nonnegative difference into two signed columns on 18 bits. Bind one group of four columns in slot order. Absorb the two ordered statement digests and the group commitment before sampling the row, time, digit and tag coordinates. For one user compute their digest locally. The peer digest may be arbitrary. Share the row contraction of each of the 121 tiles. Keep the position-weighted inputs separate even when both requests take the same route. At each round send both degree-nine messages before drawing one challenge. Each side recovers its missing value at one from its own previous claim. A sum of the two claims could cancel errors. Bind the shared 121 evaluations after round nine. Subtract each slot's own contraction at the common point. The last nine rounds retain only its own digit obligations.

At the end send the four evaluations in the committed order. The Akita statement has a weight point comprising the first nine rounds followed by nine row coordinates, plus a digit point consisting of all eighteen rounds. The other client's messages enter the transcript. Their reduction need not be checked for the local statement. Assess each false acceptance on the shared random tape. For a claim about either local failure use a union bound. Do not assume independent failure events or infer a Fiat–Shamir guarantee.

## Comparison

Use both official inputs, all three extra controls and changed peer, slot, claim and product cases. Keep the two reference requests for timing. Check every selected response against the original, with the stock Akita verifier and no access to the weight matrices or the other side's products. Distinguish delivered bytes from storage, initial startup from steady intervals, host and device peaks, reduction work from Akita and the cost of sharing from that of changing host execution. This is a public intermediate proof, with no hiding claim.

## Algebra

[F1531–F1539](../Akita/RoomyPair.lean) give the shared contraction, projection of an adaptive paired tree, the cut with authenticated weights, two shortcuts for low-round messages, the conditional history counts and wire size. A false local branch costs at most 181/q in this interactive abstraction. A union bound for either slot gives 362/q, above 2⁻¹²⁰. Common coins do not justify multiplying probabilities. The 7,184-byte reduction includes both messages, all 121 weights and four digit values. See the [axiom audit](../../bench/akita-opening-chain/results/roomy-pair/axioms.log).

[O0077](../observations/O0077-roomy-pair.md) covers ordered local replay, the public data per recipient and the two regenerated terminal failures.

[O0078](../observations/O0078-roomy-h100.md) compares paired and separate generation against the original native prover. Sharing and the Linux build target both matter. Host RSS remains higher for every configuration.

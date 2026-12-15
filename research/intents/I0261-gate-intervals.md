---
id: I0261
from: [I0001, I0092, I0191, I0250, I0254, I0256, I0258, I0259, F1658, F1659, F1660, F1661, F1673, O0103, O0105, E00960, E02127]
keywords: [Maverick, SiLU, gate clamp, affine interval, saturated tails, signed scalar, lookup compression, binary multiplicity, Akita]
---

# Can three lookups per unit check the wide gate and up projection?

Use [the specified gate](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md#7-feed-forward) of the fixed replay. The quotient gw has a balanced low byte and a signed 15-bit high part. The SiLU argument clamps that high part into [−127,127]. The original gw still occurs in the model equation. The measured integer implementation admits u from −32,768 through 32,639. The SiLU table is fixed at step 2⁻⁸ and cap 4,095. Both normalized operands still need their own proofs.

## Intervals

Let g = gw + 128. Its full domain is [−2²²,2²²). Let T have the same 65,408 values as u. Prove membership of T and u individually. For the gate use

    g = A + B · (65536 + T).

With B = 0 use every A from −32,512 through 32,511 and the row (A,0,Ts[A−128]). For the positive tail use B in {1,2,4,8,16,32,43}. Take A = base(B) + r for 0 ≤ r < B with base(B) = −256 except base(43) = 2²² − 43 · 98176 = −27264. Pair this row with the row at (−1−A,−B). Their outputs are the fixed positive and negative saturation values. Verify both plateaus against the actual pinned table. For a given positive slope the union over these rows is the integer interval

    [base(B) + B · 32768, base(B) + B · 98176).

Allow overlaps, since every witness must give the same function value. The last interval ends exactly at 2²². Using −256 at the last slope would permit invalid keys. The reflection maps the full upper tail onto the lower one and preserves the endpoint convention.

## Common table and proof

The resulting 65,236 triples and 65,408 signed scalars fit among 131,072 public rows. Fill the remaining 428 entries with duplicates of a valid row. Fix the table including its order, the trace registration and the 32-bit binary histogram before choosing independent coefficients to compress (tag,A,B,s) or (tag,T,0,0). Use [two product points](I0256-binary-trace.md) to compare occurrences and the same weighted histogram. The error due to tuple compression must be accounted for separately. Derive the field key at every public row independently. Its two-dimensional multilinear evaluation generally cannot use the old first moments of an integer index.

Each of the sixteen pieces of 1,024 hidden features uses one triple and two scalar roles. Place the triples and T in the first half of a 64-role array, u and sixteen identity roles in its second half. Pair the halves. The bottom copy correction uses the mass at locations where both children are active. Recover the final linear combination of all keys from the committed planes at the existing feature and time point.

Replace the two signed gate digits with A and B. Keep s and u. Add one T per piece and four count planes. The [267-polynomial candidate](../../bench/akita-opening-chain/results/gate-intervals/geometry.csv) has more than 2³² coefficients. Fold B and T separately and use their product in the high correction at every round. This raises the feature degree of that term to at most three. The earlier down input remains the product s · u. Neither term can be evaluated by multiplying independently extended factors first and using the product as a linear table. The same time and feature challenges must drive both reductions.

Compare the extra products to direct obligations already paid. Count local work, memory, recipient bytes, trace proof changes and reused model costs. Test dense and routed experts, extremes of the admitted intervals, signed rounding, all plateaus, arbitrary off-cube points and invalid count, key and input changes. The [lookup literature](https://www.usenix.org/system/files/usenixsecurity24-hao-meng-scalable.pdf) and [the reference segment](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-2-feed-forward-segment.md) address the broader problem of checking nonlinear operations. This test asks what can be absorbed into the present Akita trace.

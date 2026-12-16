---
id: O0248
from: [I0001, I0406, I0432, I0443, I0481, I0521, I0523, I0525, I0529, I0532, I0533, I0534, O0170, O0242, O0243, O0244, E03742, E03801, E03802]
keywords: [Qwen3-0.6B, exact prefix, sparse grid, coefficient extraction, signed attention, SiLU, teacher forcing, fixed histories, quality tradeoff]
---

# At a fixed total scale the allocation of matrix and table precision changed the result

Use all 64 complete [supplied histories](O0170-swiglu-quality.md) with 22956 input positions, 17375 prediction targets and 28 layers. Feed each new residual to the next stage, including prefill. Each history keeps its tokens and boundary throughout. The reference is the original BF16 checkpoint, with target negative log likelihood 0.155036 and 16517 matches. KL takes BF16 as its first argument. Changed counts top choices different from BF16, strong the subset with BF16 log probability gap ≥1 among 15352 such positions. Correct counts top matches to the supplied token. These scores do not check generation or the acceptance of every supplied token.

## Arithmetic

Use the [discrete divisor and exact prefix](O0243-prefix-history.md), with 2ᴱ integer units per Q10 unit. The exponent h applies to the short direction at attention. Use h=8 for the FFN, h=10 at the output, total Q and K exponents 26 and raw Gate exponent 18. Keep the original rotary, head normalization and tied logits. In [FFN](../intents/I0533-level-ffn.md) the entries are base Up, Down and SiLU exponents followed by step and level count. Round the label at each required resolution directly on the raw Gate. In the tails beyond ±16 use zero or the rounded identity. The replay uses the earlier rounded Gate and registered Up. It matched all 64 earlier prediction and normalization digests.

For rounded V use its folded registration, Q10 output, mass exponent E−12 and Q12 O. For [virtual V](../intents/I0534-level-value.md) give the base V, O and mass exponents. Use two three-bit refinements and a single threshold at the finest mass exponent. Set each coarser diagonal to the exact remaining weight. Both operators use [one coefficient](../intents/I0532-level-product.md) of the three-factor expression. Wide counts divisor rows needing a third range word out of 1308492 per procedure.

| Rule | E | h | V/O/mass | FFN | KL | Target loss | Changed | Strong | Correct | Wide |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| replay | 28 | 10 | rounded | 10/12/8/0/0 | 0.0014938 | 0.155781 | 178 | 0 | 16539 | 242869 |
| direct28 | 28 | 10 | rounded | 10/12/8/0/0 | 0.0015117 | 0.155845 | 191 | 0 | 16524 | 242851 |
| direct24 | 24 | 10 | rounded | 9/10/7/0/0 | 0.0027661 | 0.157322 | 250 | 2 | 16530 | 2240 |
| once24 | 24 | 10 | rounded | 9/9/5/3/1 | 0.0013236 | 0.155630 | 166 | 0 | 16534 | 2304 |
| once26 | 26 | 10 | rounded | 9/10/6/3/1 | 0.0013059 | 0.156108 | 165 | 0 | 16525 | 44794 |
| round24h10 | 24 | 10 | rounded | 8/8/4/3/2 | 0.0013575 | 0.155709 | 177 | 0 | 16539 | 2304 |
| round24h8 | 24 | 8 | rounded | 8/8/4/3/2 | 0.0012929 | 0.156088 | 155 | 0 | 16530 | 3200 |
| round26h10 | 26 | 10 | rounded | 9/9/4/3/2 | 0.0012840 | 0.155547 | 161 | 0 | 16538 | 44872 |
| round26h8 | 26 | 8 | rounded | 9/9/4/3/2 | 0.0012669 | 0.155923 | 163 | 0 | 16526 | 81225 |
| round28h10 | 28 | 10 | rounded | 9/9/6/3/2 | 0.0012926 | 0.155819 | 164 | 0 | 16537 | 242954 |
| round28h8 | 28 | 8 | rounded | 9/9/6/3/2 | 0.0012765 | 0.155667 | 165 | 0 | 16551 | 388431 |
| virtual24p8 | 24 | 8 | 6/6/8 | 8/8/4/3/2 | 0.0028408 | 0.159029 | 242 | 2 | 16521 | 3200 |
| virtual26p8 | 26 | 8 | 7/7/8 | 9/9/4/3/2 | 0.0015863 | 0.156284 | 183 | 0 | 16532 | 81064 |
| virtual26p10 | 26 | 8 | 6/6/10 | 9/9/4/3/2 | 0.0028007 | 0.158812 | 226 | 1 | 16529 | 80554 |
| virtual28p10 | 28 | 8 | 7/7/10 | 9/9/6/3/2 | 0.0015650 | 0.156375 | 177 | 0 | 16546 | 388335 |
| virtual28p8 | 28 | 8 | 8/8/8 | 9/9/6/3/2 | 0.0013167 | 0.155804 | 166 | 0 | 16545 | 388464 |
| virtual30p10 | 30 | 8 | 8/8/10 | 10/10/6/3/2 | 0.0012834 | 0.156145 | 167 | 0 | 16530 | 812398 |
| virtual32p10 | 32 | 8 | 9/9/10 | 11/11/6/3/2 | 0.0013010 | 0.155755 | 171 | 0 | 16541 | 1232370 |

## Paired differences

Resample the 64 whole histories 30000 times with their target counts intact. Report 2.5 and 97.5 percentiles. These are descriptive comparisons on a reused panel. The contrasts below were chosen after inspecting the means.

* At E=24 the single refinement improved KL over direct24 on 64/64 histories. The mean difference was −0.001443 [−0.001598,−0.001291], target loss −0.001692 [−0.002539,−0.000847]. These grids change matrix and label rounding together. The two-refinement round24h10 minus once24 KL difference was +0.000034 [−0.000040,+0.000111]. Once24 still had excess target loss +0.000594 [+0.000081,+0.001081] over BF16.
* Moving two exponent bits from mass to the V/O matrices under the same E reduced KL on 63/64 histories at E=26 and 51/64 at E=28. At E=28 the mean change was −0.000248 [−0.000311,−0.000187]. Virtual28p8 minus round28h8 had KL difference +0.000040 [−0.000018,+0.000099] and target loss difference +0.000137 [−0.000286,+0.000554]. Virtual24p8 had higher KL than round24h8 on every history.
* At the specific tested grids, raising E to 30 or 32 also raises the number of wide rows. The small KL changes from virtual28p8 are within the variation of these resamples. No equivalence or acceptance threshold follows.

There was no score-window fallback, attention address overflow or direction outside signed 16 bits. The largest observed attention address was 100989. Once24 had lower-divisor corrections on 11 rows and 125 coordinates. It used 2682150912 unpadded coordinate range occurrences. These counts exclude all other parts of the proof. The observations do not establish an integer lift for new inputs, a successful proof, a speedup or preserved capability.

[Procedure](../../bench/akita-opening-chain/research/level-history/README.md), [items](../../bench/akita-opening-chain/results/level-history/items.csv), [totals](../../bench/akita-opening-chain/results/level-history/summary.csv), [original comparisons](../../bench/akita-opening-chain/results/level-history/paired.csv) and [selected contrasts](../../bench/akita-opening-chain/results/level-history/contrasts.csv).

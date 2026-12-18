---
id: I0723
from: [I0001, I0634, I0646, I0647, I0650, I0654, I0656, I0657, I0722, F4441, F4445, F4484, F4485, F4487, F4499, F4503, O0354, O0357, O0376, E05190, E05194]
keywords: [Qwen3-4B-Instruct-2507, two alphabets, virtual digit, ordinary bank, tagged interval, tied vocabulary, signed commitment, Q40, GPU]
---

# Can every direction band share the same two types of range inputs?

The [swap](I0657-swap-fold.md) needs 21 alphabet tags. In the [two-alphabet proof](I0635-merged-words.md) a single tag covers an entire plane, with no per-site field tag. Keep the [head registration](../observations/O0354-head.md) and ask whether the more varied directions of the 4B model can share just the two tags with the output screen. Include the cost of the count proof, the guard for short final intervals, the extra physical bank and the trace projection. A spare commitment level is worth more than an equal number of isolated spare words.

For B=65536 and W=2²⁰ let R=X+⌊d/2⌋−dH, m=2ᵏ, d=B+(m−1)c. Use c'=max(c,1). At each ordinary channel store a signed H with a bounded sparse correction and one ordinary digit u. For k>20 assign one more e in a dense bank, separately testing e and e+B−16 against B. Use the following expressions.

| Band | C | α | β | t |
|---|---:|---:|---:|---:|
| 0 through 20 | u | 1 | c' | m |
| 21 through 24, a=m/W | u+Be | ac | 1 | B+(a−1)c |

Test u at B and V=(R−αC)/β and V+W−t at W. The guard uses a public constant. Every ordinary row thus costs four checks per coordinate including H. The bank adds two per affected coordinate. Use the existing suffix transpose with T=R−αC, keeping the range and crossing moments together through F4503. Require both directions of the integer reduction even if X is known only as a field expression. Check the full energy lift for the new width and the sparse predecessor certificate independently.

For the [tied output](I0634-wide-words.md) use the same W. Let unit U=2²², Y be the final direction times the Q10 gain and Sᵢ=Wᵢ·Y for Q12 embedding Wᵢ. For cutoff L at the last leader set b=UL−U/2−1. At step s=8192j use q nearest to Y/s, e a ceiling of the error norm divided by s and rᵢ the registered ceiling of the embedding norm. Test

    floor(b/s) − e rᵢ − Wᵢ·q + 2²⁰ listedᵢ .

A nonlisted word proves Sᵢ≤b including integer ties. An authentic exact raw dot product is required for every listed word. Test how much of the exact work remains with the grid rule of E05194. The honest construction may use the largest and smallest full logits. The verifier should not require them. Keep both greedy and the exact twenty and preserve the last response.

---
id: I0131
from: [I0001, I0007, I0038, I0058, I0085, I0089, I0099, I0117, I0123, I0127, I0129, F0499, F0501, F0502]
keywords: [maximum inner product search, tied embeddings, vocabulary pruning, norm bounds, greedy decoding, representative positions]
---

# How many full vocabulary checks can we skip by reusing each output as the next embedding?

[Maximum inner product search bounds](https://www.comp.hkbu.edu.hk/~edisonchan/publication/FEXIPRO.pdf) and [LEMP](https://madoc.bib.uni-mannheim.de/42428/1/teflioudi16lemp-draft.pdf) narrow candidates using information about fixed rows. We retain [exact decisions over the full vocabulary](I0085-greedy.md) and ask whether information already bound by Akita lets us reduce multiple predictions to one check. We make no assumption that top candidates from approximate search suffice.

## Information available in advance

Assume the model ties input embeddings and the output matrix and all request IDs are known. Every winning row except the last is necessarily checked as the next input in [I0099](I0099-row-first.md). For the final ID use its row if it occurred in earlier inputs. Otherwise use the original check or add another row to the same embedding check.

Let S be the distinct rows already published and checked. Each prediction’s normalized input x can be recovered from public intermediates. Directly compare inner products for all i∈S to confirm the winning value and smallest-ID tie rule. This adds verifier computation.

## Remaining rows

At fixed weight registration guarantee that every weight row outside S has Euclidean norm at most M. For normalized input a at a representative position, prove wᵢ·a ≤ U for every i∉S. For h≥0 and p>0, suppose

    h U + M ‖p x − h a‖₂ ≤ p (1024 z + 511 − 1024)

Then every remaining row rounds strictly below the winner’s rounded value z. Uniformly tightening the right side can exclude otherwise valid ties with candidates having larger IDs than the winner. Revert to the original full vocabulary check for positions we cannot certify. Here h is a nonnegative integer, independent of field challenge sampling. Checking the sign of the difference before squaring avoids square roots.

To exclude S from checks at representative positions, show that masking the original vocabulary projection preserves weight reduction. For example, substitute known products directly into the right side of the check only for S and fill corresponding difference digits with signed zero. All vocabulary tiles can then retain a common input. Consider implementation if savings suffice.

## Integer test and actual counts

See the [proved conditions](../Akita/HeadCover.lean). Use common p and h for every candidate with p>0 and h≥0. Let T=1024z+511−1024. For each unknown row, given a registered squared norm bound r and a bound U tied to a representative position, check only these two expressions.

    b = p T − h U ≥ 0
    r Σⱼ (p xⱼ − h aⱼ)² ≤ b²

For example, w=x=a=1, p=h=U=1 and T=0 give b=−1. Zero distance would pass the squared test alone. Including the sign check lets us recover the full vocabulary smallest-ID rule for the known row used to compute the original winner’s rounded value. Registration must bind r to the weights.

The [experiment](../../bench/akita-opening-chain/research/qwen-fold/head-cover.py) recovered final normalized inputs from public intermediates and rechecked products for known rows and raw products for every winner. We decoded original digits to find the maximum U per unknown group. For initial, middle and final predictions we recomputed full vocabulary products for comparison. Add representative positions sequentially and test each prediction against the most recent representative first. For p=1 fix h=1. For p=1,024 choose the nearest nonnegative integer to p⟨x,a⟩/⟨a,a⟩ for h.

These are results for 1,001 predictions among [all 40 cases](../../bench/akita-opening-chain/results/qwen3-fold/head-cover.csv). The 132 known rows included the final winner. Row norms measured at registration and rounded up ranged from 310 to 1,414. For specified widths we classified rows by rounding norms up to multiples of that width.

|Norm bin width|Groups|Predictions skipped p=1|Predictions skipped p=1,024|D tables for latter|Bytes for all U at 32 bits in latter|
|---|---:|---:|---:|---:|---:|
|Common|1|132|141|144|3,440|
|512|3|179|182|141|9,828|
|128|10|228|238|136|30,520|
|32|35|244|254|135|104,580|
|8|130|248|256|135|387,400|

At width 128 we tried 316,163 pairs proceeding from the beginning. Selection may require up to 323,750,912 coordinatewise products. The script formed the Gram matrix for all pairs first. Direct comparison of known rows costs another 135,303,168 products. Given the assignment, the verifier need only check inequalities for the 238 reassigned pairs. Fix U and assignments first with a digest and prove representative-position differences for unknown candidates. For known rows substitute actual products on the right to set integer differences to 0. The same constant correction applies to signed 3-bit representation as elsewhere.

This would save 20 of the original 156 tables, or 125,829,120 B. Skipping 37,028,626,432 vocabulary products requires preparing assignments before computing those products. These counts used every product of the original proof. There was no benefit in the 3 cases with 17 or 8 predictions and the long example contains much repetition. Keeping these distinctions in mind, test the effects on computation, communication and verification in an implementation.

---
id: I0774
from: [I0098, I0181, I0278, I0435, I0502, I0753, I0761, I0767, F0058, F1880, F1884, F1885, F1890, F3394, F3395, O0117, O0212, O0415, E02284, E03549, E05476, E05477, E05478]
keywords: [causal attention, triangular margin, switched quadratic, sparse scatter, uniqueness, zero plateau, block incidence]
---

# Can a block prove either a zero tail or exact scores at the same degree?

A triangular comparison can omit many keys in the [long histories](../observations/O0415-long-margin.md). A separate authenticated bitmap, an expensive score-square reduction and the cost of the explicit complement were obstacles in [I0278](I0278-moment-tail.md) and [I0502](I0502-mass-tail.md). Reconsider the bitmap after the [zero-extended scatter](I0761-tile-tags.md).

## One record per explicit block

Tile each row by fixed groups of B prior keys. Leave its incomplete interval including the diagonal explicit. Write dⱼ=gⱼ−T. For the [odd rule](I0767-odd-total.md), T=17230 permits omitting a site with zero current and zero correction. An explicitly used boundary correction still needs its genuine gap. For both labels use T=17231. Bind a nonnegative center c and slack w per group. An explicit record has a group address and B table gaps, including the zeros of the exponential. Scatter a unit m and the offsets xⱼ=g′ⱼ−T by summation. An invalid address must be ignored by all uses including mass, labels and value. No ordering of addresses is required.

Enforce two identities per group. Both are quadratic in the local arrays, with uⱼ=dⱼ−xⱼ−c.

    m(m−1+c) = 0
    Σⱼ uⱼ(uⱼ−1+m) + 2w = c(c+3)

The first equation implies either m=0 or m=1 and c=0. Use the integer bound 0≤m+c<P. This argument takes place before using the range of any scattered offset. A long list of duplicates can have arbitrary large raw second moments. The second equation on a hit becomes Σ(dⱼ−xⱼ)²+2w=0. On a miss it recovers exactly the triangular margin m(c)=w+1 of I0502. The factors change roots without an extra product. Batching both relations needs a fresh coefficient after binding the arrays.

## Preconditions for the integer lift

Pin a true diagonal gap by a direct linear equation. Bound score differences independently. Then a free field shift has a bounded integer representative relative to that diagonal, before any quadratic comparison. Bound every explicit gap through its table. On an omitted block the reflection d ↦ 2c+1−d preserves H(d−c). The triangular condition therefore implies 0≤d≤2c+1. Even the advertised 17-bit upper bound can be recovered by limiting c. Fall back to an explicit block when any width condition fails.

The comparison has to charge c and w on every block, the record addresses, the exact B-word records, the authenticated scatter, the extra score products and the row fragments. The true scores still vary on the entire causal triangle. A savings in the source lists alone implies no speedup. The score identity, incidence and the sparse lookup must use the same fixed witness. The old single central coefficient trick for matching heads applies only to linear projections of the scattered vectors after reducing their products.

## Price on final queries

For a group of B prior keys the direct reference uses 17B bits. With a 32-bit address and 32 bits of center and slack on every block, a fraction p of covered groups wins precisely when p > 64/(17B+32). Width eight needs more than 8/21. This fails on the 1024 sample and succeeds on all longer [sampled final queries](../observations/O0416-switched-tail.md). Select the ordinary representation when the fixed grouping is unfavorable. The [rotary energy](I0775-rotary-energy.md) bounds the lifted polynomial without an added head range query for the checked registration.

[AnchorBlock](../Akita/AnchorBlock.lean) connects both field equations to the direct anchor, the valid record fiber and the integer lift. The tighter spread of I0775 accommodates up to 131072 positions per certificate in that conditional bound. Both honest encodings and the downstream row implication are checked. In particular, at T=17230 an omitted boundary gap may have positive predecessor. Choosing zero is legal there. The authenticated odd row total must still hold, so any needed boundary corrections remain explicit. [I0776](I0776-tail-product.md) reduces the two local equations to one wire product per lane.

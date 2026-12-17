---
id: I0588
from: [I0587, O0288, I0216, I0288, F1472, F1474, F1991, E04175]
keywords: [two poles, range check, CUDA Graphs, GKR, copy coordinate, secant, quadratic correction, Fiat-Shamir]
---

# Can we keep the pole coordinate last and still pay for a single table?

The largest phase in [O0288](../observations/O0288-device-author.md) scans shifted versions of a common array of 16-bit words. The two roots and their evaluations are required. The intermediate copies of the leaves need not be materialized. Test the secant from [I0216](I0216-two-points.md) inside each sumcheck, preserving the wire, branch order and every Fiat–Shamir input. Earlier uses changed the leaf relation or projected the copies first.

After any sequence of low-coordinate folds, each pole still differs from its interpolation by a constant. For a product the weighted secant adds the same correction to both sibling endpoints. The difference product cancels the shifts. With a normalized suffix these terms should change only the constant coefficient of the outgoing cubic. Restore both poles at the last round, including their actual terminal values. There is no division by a possibly zero challenge.

The first round admits an additional specialization. Each endpoint is a public second moment minus the interpolated pole times the sum of the two words, plus their product. Can one accumulate those statistics with small integer multipliers before introducing the pole? Check the signed product bounds and the actual direction of the tree's bits. Require an independent reader and byte-for-byte comparisons on the same CUDA device before judging speed or peak memory.

[F3927–F3934](../Akita/PoleAxis.lean) give the low-round message, first-round moments, restoration and scalar bounds. The proof terms use F1474 in the projection. In particular the common shift must also cover padding, and a truncated suffix must use its actual mass. A separate CUDA test is required to check the bit order, field implementation and peak working storage.

[O0290](../observations/O0290-pole-axis.md) finds a 23% decrease in the large range phase while preserving every proof byte. An indexing failure in the draft distinguished the child bit from the current folding bit. [I0589](I0589-device-endpoints.md) considers replacing the entire first scan of endpoint statistics by two already bound evaluations.

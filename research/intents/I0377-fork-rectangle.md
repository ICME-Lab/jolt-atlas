---
id: I0377
from: [I0048, I0361, I0376, F2499, E02717, E02719, E02721]
keywords: [nested challenges, special soundness, Kővári–Sós–Turán, density, common denominator, quadratic extraction]
---

# When can three outer branches share an inner difference?

In the [two-axis Fold](I0376-nested-gram.md), extracting one column at a fixed outer point uses a quotient of two inner responses. Three unrelated inner differences can make the next short-kernel bound expensive. When can the same two inner symbols be chosen in all three rows, leaving a third inner symbol free to vary?

## Count inner pairs

Let L be the number of possible outer symbols on a fixed coordinate line and n the number of symbols for an inner coordinate. Let Uₐ be a set of accepted inner symbols in row a, using one fixed choice of other inner coordinates *within* that row. The choice can depend on a. With kₐ=|Uₐ| and P=Σ kₐ, suppose each distinct inner pair belongs to at most t rows. The [incidence argument of Kővári, Sós and Turán](https://ocw.mit.edu/courses/18-225-graph-theory-and-additive-combinatorics-fall-2023/mit18_225_f23_lec_full.pdf#page=38) gives

    P² ≤ L Σ kₐ² ≤ L(P+t n²).

Count ordered pairs including the diagonal for the second inequality. For positive integer D, if n≥2D, P≥Ln/D and L>2tD², then P≥2L and P²>2Lt n². The inequalities are incompatible. The same proof permits a subset of rows while retaining L in the hypothesis.

Discard rows of size at most two. At density at least 1/D+2/n on the original line the retained mass suffices. Taking t=2 gives three rows with one common pair and at least one more accepted symbol in each. No assumption on the distribution of the accepted sets entered the argument.

## Applying the count

For independent uniform symbol vectors and a fixed accepting set, fix an outer coordinate. Average over its other coordinates and select a line with at least the global acceptance density, averaging over the entire inner vector. For any desired inner coordinate, a largest fiber in each row has at least the row density. The count therefore applies separately to every desired original coordinate. Other outer coordinates can be chosen differently for different outer lines.

For the weighted variant, keep a common set of rows whose full inner density exceeds 2/n. The lost mass is at most 2L/n in row-density units. Every retained row supplies three inner forks in some fiber for each column, and the pair count applies separately to the retained fibers of each column. The resulting reference rows can differ between columns. To infer the weighted outer diagonal one still needs all their secants to agree on the whole retained set.

The conclusion is existential for fixed exact transcripts. It does not give a uniform sampler for the rectangles, an efficient rewinding bound, or a security estimate after transforming to a noninteractive protocol.

See [F2588–F2591](../Akita/ForkRectangle.lean) and the [axiom inspection](../../bench/akita-opening-chain/results/fork-rectangle/axioms.log).

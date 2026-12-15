---
id: I0323
from: [I0144, I0264, I0266, I0270, I0274, I0291, I0293, I0321, I0322, F2282, F2289, E02530, E02532]
keywords: [constant runs, translated residual, optimal cover, variable widths, quantized activation, address count, Cartesian product, histogram]
---

# Which residual table sizes minimize the number of addresses?

Assume a fixed interval of admissible integer inputs with a monotone output function. Each output fiber is one run of length n. Each ordinary address fixes the output and chooses one residual type. Every allowed residual with that address must stay inside the run after translation. Require coverage of the whole run. An optional marked zero has its own reserved address and a public multiplicity. If other zeros can occur they still need an ordinary address.

## Exact tradeoff for a prescribed set of sizes

Let S be the allowed residual cardinalities. Let b be the largest positive member at most n. If it does not exist this run cannot be represented. Otherwise the least possible number of addresses is

    need(n,b) = 1 + floor((n−1)/b).

Every address covers at most b inputs, including for disconnected residual sets and arbitrary in-run placements. Conversely use the common interval [0,b) for every address in the run, relative to starts min(ib,n−b) for i from zero to need(n,b)−1. For any relative input x, address floor(x/b) still works when the final window is shifted back. The two bounds agree. The construction works simultaneously on every run, sharing a residual alphabet wherever the same width is selected.

## Finite optimization

Minimize the sum of the selected sizes for a fixed address budget, without requiring a type for each distinct label. Sort the distinct run lengths in increasing order, retaining their multiplicities. A width can serve a consecutive block of lengths. Indeed using the largest eligible selected width never increases the address count, so there is an optimal assignment of this form. Within each segment replace the width by the largest ceil(n/c) for its present run lengths n and assigned counts c. This preserves the fits and cannot increase the width. It suffices to enumerate those integer breakpoints. The finite program combines the resulting segment costs by adding the address counts with multiplicity and each selected width once. Coincident sizes can be merged. The special marker costs a single public factor with known multiplicity.

The model assumes translation and a constant output per address. If the output can also depend on the residual, the cardinality bound for one run may fail. Extra constraints excluding some values inside a selected window, separate external bounds trimming the last run, adaptive codebooks, non-monotone maps and an input distribution can change the problem.

## Why separate model families?

The Q10 exponential has 39 distinct positive values. The clipped comparison has 966. Each has a zero plateau. Before accounting for the marker, a single 16-bit address cannot even recover two independently chosen labels in the latter case. This motivates checking the cost of a residual that also returns a value or a dictionary tailored to a restricted support.

[Theorems F2290–F2298](../Akita/FiberCover.lean) and [axiom checks](../../bench/akita-opening-chain/results/fiber-cover/axioms.log) include the single-run equivalence, shrinking, monotonicity and the 967-label obstruction. The table data and the optimization of specific proof layouts are separate questions.

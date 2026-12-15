---
id: I0211
from: [I0001, I0070, I0081, I0167, I0170, I0175, I0207, I0210, F0114, F0115, F0173, F0175, F0885, F0887, F0894, F0946, F0947, F0986, F0987, F0988, O0062]
keywords: [counter bitness, tagged sumcheck, barycentric coordinates, tensor product, fixed errors, query budget, state opening]
---

# Can we mix forty million bit tests with a short draw of known degree?

[The original counter check](../../bench/akita-opening-chain/research/qwen-fold/counts.inc) uses one equality point and 35 more field coordinates per panel. [I0210](I0210-split-checks.md) needs up to 20 panels. The original [conditional ledger](../../bench/akita-opening-chain/results/guard-budget/application.csv) assumes a loss based on output length at stage 3030. It does not prove that loss.

Use [polynomial fingerprinting](https://community.wvu.edu/~krsubramani/courses/fa01/random/lecnotes/lecture10.pdf), [tag separation](I0081-tagged.md) and the [two-axis test](I0170-reciprocals.md). For each group of two Boolean coordinates choose three independent field elements x, y and z. The four weights are 1−x−y−z, x, y and z. They sum to one and can select an arbitrary single coordinate. Take the tensor product of eight such vectors for rows and five for tags. Ignore the row coordinates for scalar claims. Give each of the 32 columns of each panel a separate tag, each total its own tag and the two joined forest reads distinct tags. Use the same tag for all terms of a single joined read. Reserve the all-zero tag to isolate any constant contribution independent of the draw. Does one wrong entry force a nonzero polynomial of degree at most 13 in 39 variables?

For a sumcheck over the original binary axes, compute each public row factor by multilinear interpolation of its four weights at two coordinates. This has individual degree one even when its two coordinates are dependent inside the factor. Avoid changing the Akita point or allocating a dense extension table for every bit. Check the original successful control, a full split proof and regenerated errors that preserve global totals. Price only the transition from fixed errors to a mixed residual. Subsequent state reductions, extraction of common digits and the cost of the other fresh queries need separate evidence.

## Fixed-error bound

[F1444–F1457](../Akita/CounterMixer.lean) prove the tensor formula, separation, total degree and a conditional Schwartz–Zippel bound for an arbitrary alphabet and sparse tags. [The axiom check](../../bench/akita-opening-chain/results/counter-mixer/axioms.log) includes all fourteen results. For the four-way choice the bound is 13/q at a single uniform draw over the field of order q. In particular the local 124-bit price for this mix is zero under these conditions. The original arity-based sensitivity estimate at 20 panels would allocate six bits. The two reductions need matching public interpolation of the mask at the final binary point. The degree bound does not justify any claim about extraction.

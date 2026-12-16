---
id: I0371
from: [I0001, I0154, I0159, I0169, I0186, I0256, I0266, I0367, I0368, I0369, I0370, F0784, F0918, F0919, F0920, F1140, F1144, F2548, F2549, F2550, F2551, F2553, F2554, E02695, E02697, E02698]
keywords: [frequency classes, aligned runs, virtual product, periodic repetition, mixed cells, equality mask, dyadic layout, Akita]
---

# Can a length-N product use one physical copy per dictionary key?

Yes for the table side of the [two bag identities](I0367-frequency-classes.md). The frequency-expanded list has exactly N active factors. All occurrence computations and both [independent tuple trials](I0368-tuple-classes.md) remain. The product reduction can use the ordinary binary tree with a unit tail. The compressed array representation is internal to the prover.

## Align only the rows

Split each class length mⱼ into its distinct powers of two. Sort the resulting chunks by decreasing exponent a, breaking ties publicly. Put one copy of each 2^a-row chunk into the permutation U and j consecutive copies into the expanded list W. Allow j=0. Each earlier length in each list is divisible by 2^a. Thus both origins are aligned for the same low bits, regardless of the number of copies. For example a four-row chunk repeated three times followed by a two-row chunk repeated five times starts at addresses 0 and 4 in U and at 0 and 12 in W. The lists use 6 and 22 entries. A binary product still pads them to 8 and 32 separately before any common outer arrangement.

Let C be the number of positive chunks. It is at most the sum of bit lengths of mⱼ, bounded by [4 floor(√(2N))](I0369-spectrum-size.md). For the ordinary list add at most the bit length of the zero class. No expansion of j into bits or power-of-two rounding of j is needed.

## Layer and prover order

For one pole and one tree, store chunks and their cuts in address order. At depth h from the leaves, each cell is the product of 2^h aligned entries. In the descent, form adjacent child pairs and bind the lowest remaining address first in each [quadratic round](I0154-weighted-rounds.md). After a total of t adjacent reductions a cell depends on exactly one aligned interval of length 2^t. Use the same representation for pair formation, interpolation and trial evaluation.

1. Inside a chunk of original width w=2^a with t≤a, both ends remain aligned. Store one period of w/2^t entries plus its copy count. Applying any common binary operation to adjacent cells halves this period. When a period contributes to a weighted round, sum one array with the low equality weights and multiply by the mass of the contiguous high copy interval.
2. When t>a, any cell fully inside that run sees identical low rows in the same order and is constant across complete cells. Store one value and two integer endpoints. Include the unit tail as a constant run.
3. A cell with an interior cut can be formed from its actual children. Merge coincident indices. Every such index equals the quotient of some cut by 2^t. Store at most one mixed value per cut. Sorted addresses and their shifted quotients allow a linear scan per step. Include the constant endpoints adjacent to cuts even after an entire run has disappeared.

For one fixed layer, generate prefix and equality masses for all truncated cuts by a single high-to-low sweep per cut using [the three-mass recursion](I0370-repeat-blocks.md). Use floor for the last interior right endpoint. For a nonaligned left endpoint use floor plus its equality mass to implement a ceiling. The first fully covered cell is at ceil(start/2^t), and the exclusive upper bound is floor(end/2^t). An empty interval contributes zero. This accounts for the weights of mixed cells as well as complete intervals. Generate each full low weight vector in time proportional to its length.

Ignoring constant factors for the finite number of arrays and the two messages of a round, the row lengths over height h and subsequent round i sum to at most 4M by two geometric series. One constant allowance per chunk and cut contributes O((C+1)d²) at depth d. This gives O(M+(C+1)d²) field operations on W with its unit tail, besides layout generation. The augmented ordinary tree needs the zero class too. At fixed height, stored periods and mixed values require O(M+C+1) entries. Retaining all product layers and one layer's endpoint cache costs O(M+(C+1)d). These bounds assume public word-sized offsets and already formed factors. For a small N and a huge unused dictionary, using M in the expanded bound is conservative. The Lean lemmas cover the component identities and visit sum. They do not formalize a time model or transcript implementation.

## Verification at one physical point

Let the global leaf point be x followed by y, with a low bits in x. Write P(y,k) for the equality weight of integer indices below k and w(y,k) for the individual weight. For a virtual chunk starting at 2^a k and a physical one at 2^a p, the virtual coefficient of physical row i within the chunk is

    w(x,i) [P(y,k+j) − P(y,k)].

For U replace k by its own block index and j by one. The tail of ones contributes a public affine constant. Combine role, trial and source masks additively. A plain quadratic sumcheck over the physical table reduces the resulting dot product to an ordinary Akita read and the public mask evaluation. For a fresh physical point r followed by s with r of length a the latter has chunk contribution

    w(s,p) [P(y,k+j) − P(y,k)] ∏ₗ ((1−xₗ)(1−rₗ)+xₗrₗ).

This is O(d) per chunk. Coordinates of the permuted tuples must be bound before the trial tags. If the two trees use different leaf points apply the formula to each separately. No inversion or public work proportional to any j is involved. Charging the extra reduction, physical placement, metadata, public dictionary product and verification across all requests is essential.

See [F2556–F2564](../Akita/AlignedRuns.lean) and the [axiom inspection](../../bench/akita-opening-chain/results/aligned-runs/axioms.log).

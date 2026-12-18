---
id: I0670
from: [I0001, I0308, I0432, I0435, I0658, I0661, I0665, I0668, I0669, F4521, F4551, F4552, F4553, F4577, F4578, F4583, O0360, E04735, E04742, E04747, E04749]
keywords: [exact output error, residue class, minimum and maximum, min-plus convolution, integer simplex, weighted mass, quantization verification]
---

# Can we certify the effect of rounding without enumerating input rows?

For a row of nonnegative integers with sum M consider the candidate floor(n/D) and fine reference floor((Hn+E)/(HD)). Both n and E are affine on that row. [F4578](../Akita/CornerReads.lean) needs only n modulo D and E to test a local tolerance. In contrast to a global error interval, different remainders can have different worst errors. This mattered on the [selected BF16 matrix](../observations/O0360-dyadic-rows.md).

Use one symbol per coordinate, storing its contribution to n modulo D and to the fine error as a signed integer. A row is a word of M symbols up to permutation. Add any bias only once at the end. At every attainable residue, retain just the true minimum and maximum errors. Check if the same information suffices after concatenation and if it captures the exact output test, including failure. The minimization uses the usual [min-plus product](https://people.csail.mit.edu/virgi/6.s078/lecture8.pdf#page=1), here on residues. Also consider a threshold on a segment joining two coordinates when M is so large that a table indexed by D would be expensive.

Compression must preserve extremal witnesses. Treating an unreachable error as a counterexample, or replacing a heterogeneous remainder condition by a global worst error, can obscure an exact candidate.

## Result

[F4588–F4594](../Akita/ResidueExtrema.lean) give an exact rule. A summary consists only of members of the original set and brackets every original error from above and below by retained entries with the same key. This property composes when summaries are reduced again. It composes across independent sums. Consequently the same compressed set can be used for both arguments of a doubling step, with independent choices from its two copies.

For each attainable key k, storing the two endpoints suffices. The test on the signed error can be any predicate closed under interpolation between two accepted integer values at that key. The [rounding test](I0669-corner-reads.md) is one instance. In particular failure is witnessed by an attainable endpoint. For a composite key the same statement also retains correlations between several residues.

At modulus D a dense table has at most 2D retained entries. Repeated squaring uses O(log(M+1)) joins after pooling symbols. The direct dense join takes O(D²) integer operations. This can be expensive when D grows with M. Sparse reachable sets and pairwise threshold witnesses offer different reductions. The bound assumes a full mass simplex and a fixed grid. A per-coordinate cap or a dependent pair of blocks needs a separate support argument.

[The all-mass test](../observations/O0361-dyadic-masses.md) uses the recurrence while the tables are small, then excludes all larger masses by a two-coordinate witness.

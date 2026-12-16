---
id: I0368
from: [I0001, I0167, I0256, I0261, I0262, I0263, I0264, I0266, I0350, I0367, F0310, F1468, F2441, F2442, F2443, F2444, F2531, F2533, F2535, F2536, E02682, E02683]
keywords: [tuple compression, frequency classes, grand product, formal polynomial, independent tags, permutation, joint trial]
---

# Can two evaluations check a frequency permutation of arbitrary tuple width?

Use the [same class assignment](I0367-frequency-classes.md) for uncompressed rows a=(a₀,…,a_d). Fix the public dictionary, the occurrences, the whole private permutation and its class lengths before any trial. If an occurrence is a virtual value, its determining data must already be fixed. At each trial take d+1 independent field draws z,t₁,…,t_d. Use one linear factor per row

    z − a₀ − Σ_{i=1}^d aᵢ tᵢ.

As a formal polynomial in z over the ring of polynomials in t, the product is monic. Its roots in that ring are exactly the affine row labels with multiplicity. The labels are injective as polynomials by evaluating at zero and the coordinate units. Total degree of each factor is one, independent of the number of columns. Thus two different bags of at most n rows each give a nonzero difference of total degree at most n.

Use a fresh whole vector in each of two trials, sharing it across both tests within a trial. For a field of size Q, the fixed-prefix probability of passing both trials with a wrong permutation or wrong expanded bag is at most

    max(M,N)² / Q².

M and N are the dictionary and occurrence lengths checked against the same public metadata. No additional row compression loss is needed in this experiment. If all tuple coordinates have random tags, append a fixed zero as a₀. Alternatively the coefficient of one independently represented column can be fixed to one. Both tests and both trials must be enforced. The later product reductions, linkage of terminal coordinates to original data, independent accepted statements and commitment security remain separate.

## The order matters

For two different rows (0,0),(0,1) a shared tag t=0 erases the difference at every z. Only changing z gives at least 1/Q probability in that example. The [attention control](../../bench/akita-opening-chain/research/causal-maverick/attention.py) uses one set of four tags and two shifts. Its measured results cannot be cited for this changed transcript. In particular, the two true tuple compressions can have different private slopes. Any attempt to collapse the trial axis at the bottom product must check the assumptions of [I0358](I0358-affine-copies.md).

See [F2539–F2544](../Akita/TupleClasses.lean) and the [axiom inspection](../../bench/akita-opening-chain/results/tuple-classes/axioms.log).

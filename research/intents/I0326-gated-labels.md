---
id: I0326
from: [I0144, I0185, I0266, I0272, I0285, I0286, I0292, I0321, I0323, I0324, F1967, F2282, F2295, F2298, F2302, E02537, E02538]
keywords: [transposed cover, gated histogram, weighted lookup, exponential plateau, marker mass, residual label, sparse direction]
---

# Can the residual supply the labels that do not fit in a packed address?

[The 967-label bound](I0323-fiber-cover.md) applies when the address alone gives the label. Exchange the roles of an address and its residual within each tag. For one fixed residual r the possible inputs are r plus the starts of every address of that type. The residual now determines the output. Thus F2295 applies with the two cardinalities exchanged. Use one common set of A starts from 0 to A−1 for every positive run of length n≥A. For a run starting at l use residuals

    l + min(iA,n−A),     0 ≤ i < ceil(n/A).

Use a different set of starts for the zero tail. Reserve one more address, with its own tag, for the marker. All of these are legitimate [anchored tags](I0321-anchored-tags.md). The residual set may be disconnected within a tag. At A=16 the positive part of the clipped table needs 18,456 residuals. There are then 239 starts left for the zero tail in a byte. Packing two of those bytes into a 16-bit Akita entry is feasible even though there are 966 positive labels.

## A single weighted table

The early code fixes the start, the tag and the indicator g of a positive or marked class. Fix the candidate row references and all inputs to the projected output with weights w. These weights can be private but have to be fixed before the next challenge. Take two functions on the residual keys, the output e and the marker indicator δ. Use the two directions bᵢ=wᵢgᵢ and the constant one. In the [affine test](I0286-affine-lookup.md) bind the four cross totals first.

| Function | b | Unit |
|---|---|---|
| e | requested result | unweighted output sum |
| δ | weighted marker mass | H live rows |

Draw λ. Bind one table with weights b+λ, then use two fresh poles and the two combined function targets. On a zero-tail key the honest table entry is λ times its ordinary multiplicity. The large zero side can use short counts in the early commitment, leaving only the positive and marker bins for the late field vector. A dense weighted table is another possible price. If the typed assignments are wrong, the same affine test still has to establish membership and the marker count. Only after those conditions hold does [F2302](../Akita/MarkerResidues.lean) allow dropping g from the output. This avoids assuming the types in the soundness argument that enforces them.

At a fraction endpoint with coefficients Aᵢ,Bᵢ, an individual address c contributes

    Aᵢ(κ tag(c)−start(c)) + Bᵢwᵢ g(c).

The other terms use the row reference, score and λ. Include any row mark projection. For a tuple address each extracted coordinate defines a function on the same packed symbol. Apply [the column reduction](I0272-column-lookup.md) to these fixed linear reads, with fresh randomness and a separate late vector on the packed alphabet. The private coefficient read Bᵢwᵢ still needs authentication. Evaluating the functions after interpolating the packed source would not give their multilinear reads.

## What is guaranteed?

[Theorems F2303–F2308](../Akita/GatedLabels.lean) and [axiom checks](../../bench/akita-opening-chain/results/gated-labels/axioms.log) cover the terminal identity, the short zero bins, marker lifting and conditional loss. For N fixed occurrences, residual alphabet of size D and field size q, the bound for the affine projection and both poles is 1/q+(N+D−1)²/q². The theorem assumes the implication from admission to the correct gated per-cell output. The anchored row proof, the integer map, proof of the claimed inputs and the packed address lookup have their own obligations. A smaller alphabet alone establishes no timing benefit.

---
id: I0761
from: [I0272, I0282, I0363, I0426, I0436, I0711, I0717, I0753, I0755, I0759, I0760, F0949, F1802, F1810, F5251, F5252, F5266, F5600, F5636, F5640, E05374, E05375, E05376]
keywords: [tile diagonal, monomial projection, complementary codes, zero extension, unguarded lookup, sparse labels]
---

# Can malformed records be harmless by definition?

Restrict the [scatter](I0753-label-scatter.md) to valid addresses on a common tile. A stray record contributes zero to both labels everywhere, including every dense terminal and value check. The dense labels still have to be fixed over the base field before testing the gap product. All the downstream uses under consideration are linear in those same labels. This convention cannot excuse an invalid true gap, a wrong count, an out-of-bounds physical load or a missing inference constraint.

## A diagonal projection without sending the other coefficients

Revisit the [tile consistency test](I0755-grouped-labels.md). After fixing the projected target T, multiply the query functions on tile g by the monomial with exponents a(g) and the key functions on tile h by the monomial with exponents m−a(h). Take distinct codes with 0 ≤ a ≤ m componentwise. Compare the resulting sum with T times the monomial of exponent m at a fresh point. An honest list uses only matching tiles. Even for an arbitrary list the coefficient of m is exactly the desired contribution. Off-diagonal terms cannot repair a wrong value of that coefficient. They may cause rejection of a malformed list with a right target, which is harmless for completeness. All original contributions, tags and T have to be fixed before the draw.

This applies the normalization tags of [I0711](../Akita/PowerTags.lean) to a different problem. Total degree is at most the sum of m plus the largest difference of code weights. With b literal tile bits take all mᵢ=1. The charge is at most 2b field units. Using distinct constant-weight words makes the degree equal to their length as an upper bound. A one-variable code costs at most 2(G−1) for G tiles. Compare arithmetic and evaluation costs as well as degree. The tests need no inverses and the equality is exact also at zero coordinates.

## Only one private label projection

Absorb the query tag into A,C,B,X and the key tag into L,V,Y, where L was the constant one. Extend all of these columns by zero outside the respective dictionaries. Continue with [the sequential tables](I0759-sequential-reads.md). The query weights on a chunk are

    (e ΣL, f ΣL, e ΣV, h ΣY).

Use powers 0,1,2,3 and reversed powers on the columns. The tracked coefficient is 3 and the message has degree at most 6. For the query draw r and query terminal weights θ, the entire remaining weighted read uses three key columns L,V,Y against the following record weights

    θ (e+r f, r²e, r³h).

Here the tracked coefficient is 2 and the message degree at most 4. At key draw σ and endpoint weights φ there is just one label read

    Σⱼ φⱼ θₒ₍ⱼ₎ ((1+σ r²)eₒ₍ⱼ₎+r fₒ₍ⱼ₎+σ² r³ hₒ₍ⱼ₎).

Use the [joint contraction](I0760-joint-cuts.md) for each public block. When multiple terminal points occur, combine their fixed obligations with fresh linear challenges and retain every point in the calculation. Independent address reads, padding, pole exclusions, histogram commitments, dictionary checks and private cut authentication remain chargeable. Unlike a literal guard, the unit-free check makes no claim that the auxiliary addresses are valid. A projected total is a sum over the dictionary even if the input support is larger. The rational comparison still includes every physical record.

The full scatter can use a different tile code at each public scale. Derive the aggregate charge under shared draws by identifying a fixed wrong claim before drawing the tags. A batch with a different grouping, density or integer label rule needs its own cost evaluation.

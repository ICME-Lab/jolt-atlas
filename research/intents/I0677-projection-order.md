---
id: I0677
from: [I0001, I0409, I0411, I0432, I0673, I0676, F4619, F4641, F4647, F4648, E04772, E04773, E04774, E04775]
keywords: [worst-case projection, signed permutation, rearrangement, symmetric inputs, weak submajorization, integer inference, input caps]
---

# What does simultaneous tail optimality buy on an actual product?

[The signed coefficient theorem](I0676-universal-greedy.md) compares sorted magnitudes of weight errors. A fixed activation vector sees their locations and signs. Determine exactly which absolute projection tests are protected by this comparison and give failure cases for weaker input symmetries.

For signed differences a,b, consider the following test. For every x there exists y with the same multiset of absolute values such that |x·a|≤|y·b|. In particular an upper bound on |y·b| transfers to a whenever the input family is closed under signed permutations. This includes signed arrays with a common component cap and a prescribed absolute mass, or a specified sum of squares. No assumption that every row of a particular model can be permuted is intended. On a restricted set the theorem controls the symmetric envelope.

Try to prove both directions between this test and the comparison of sums of (|aᵢ|−t)⁺ and (|bᵢ|−t)⁺ at all real t. The formal reduction should work over arbitrary real inputs. The construction can retain integrality for integer inputs. For a [nonnegative simplex](I0673-capped-mass.md), use a different comparison that exploits its fixed sum.

## Exact test

[F4649–F4655](../Akita/ProjectionOrder.lean) prove the equivalence. For nonnegative multipliers x, place the entries of |b| in the order of x. Each strict upper set of x contains top entries of the reordered |b|. At its smallest selected value the threshold test bounds the sum of |a| on that same set. Adding successive layers of x proves the desired inequality. Matching the signs attains the unsigned product. Conversely take a binary multiplier supported where |aᵢ|>t and align to a. The chosen terms of the competitor minus t never sum to more than the sum of its positive excesses.

Thus the [signed radix-24 minimizers](I0676-universal-greedy.md) have the least worst absolute projection error over every family closed under independent sign changes and permutations. This need not include an actual activation set. Equivalently the guarantee holds on the symmetric envelope of any one observed profile of input magnitudes. Taking all permutations of k ones and the remaining zeros with arbitrary signs proves the sum-of-k-largest result. A prescribed Euclidean norm, a common cap, a prescribed absolute sum and any intersection of these conditions also work.

For an explicit failure with nonnegative inputs take targets (2,−1,−1,−1), cost at most one signed digit and all permutations of (1,2,2,2). The unique unweighted quadratic optimum is (1,0,0,0), with squared error 4. Products of the residual have magnitude 5 or 3. At the same cost, (0,−1,0,0) has squared error 6 and worst absolute product 2. The sums of the two residual vectors differ. A known total of 7 allows a constant bias to remove that part of the discrepancy. Whether an analogous optimal construction exists with this extra freedom is a separate question.

---
id: I0720
from: [I0001, I0658, I0701, I0702, I0713, I0715, I0719, F2210, F2211, F3460, F5054, F5342, F5343, F5357, F5452, E05106, E05160, E05165, E05166, E05167]
keywords: [bit transposition, four sites, eleven words, linear spill, virtual low word, fixed lookup functions]
---

# Can four fully local source decoders attain the eleven-word lower bound?

Use four 14-bit upper addresses and four 14-bit bases of the [edge decoder](I0715-edge-energy.md). Keep the four 16-bit low tails virtual. Split one linearly read base into seven pairs of bits, each appended to another 14-bit word. Investigate the cost of evaluating the missing base, upper bit and step from the seven raw words, and how many functions are needed by affine readers.

Require complete coverage at the same divisor and for every prescribed feasible retention set. Count logical and explicit positions independently, and distinguish auxiliary table functions from the number of inputs that must be shown in range. The lower bound in [I0719](I0719-source-projection.md) is for fixed local decoding and leaves room for [nonlocal tests](I0718-walsh-choice.md).

## Eleven positions suffice

[The seven-word transpose](../Akita/EdgeSpill.lean) uses R=4, qᵢ=⌊wᵢ/R⌋. Read the four upper values from the first four q and three bases from the last three q. The missing base is Σ Rⁱ(wᵢ−Rqᵢ). [F5457–F5460](../Akita/WordRow.lean) give the signed height and tail for upper u and base b.

```text
h = b − 8191 − high(u)
l = X − d(b−8191) − 65536(u−1−step(u)−16382 high(u)) + floor(d/2)
```

[F5461–F5464](../Akita/EdgeTranspose.lean) prove the exact comparison equivalence, integer reconstruction for the stated bounds, and optimality in the four-site fixed source decoder model. At 1024 sites the new form costs 1795 explicit words, including three scalar slack words, and 2819 range positions with the virtual tails. The separate base and upper form takes 2051 and 3075 respectively.

[The affine reads](../Akita/SpillColumns.lean) need at most three auxiliary functions, q, high(q) and step(q), independent of d. Only q is needed on the last three words. All seven contributions separate exactly, with a constant bias. This gives 15 additional values at seven inputs, up from eight at eight inputs. The matching per-input lower bounds suggested by E05168 and E05172 remain open. These accounting differences do not by themselves predict performance. The deterministic layout requires the [edge interval and arithmetic](I0715-edge-energy.md) and is not a drop-in change to the earlier once24 normalization ladder.

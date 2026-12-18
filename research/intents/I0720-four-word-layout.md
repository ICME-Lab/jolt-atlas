---
id: I0720
from: [I0001, I0658, I0701, I0702, I0713, I0715, I0719, F2210, F2211, F3460, F5054, F5342, F5343, F5357, F5452, E05106, E05160, E05165, E05166, E05167]
keywords: [bit transposition, four sites, eleven words, linear spill, virtual low word, fixed lookup functions]
---

# Can four fully local source decoders attain the eleven-word lower bound?

Use four 14-bit upper addresses and four 14-bit bases of the [edge decoder](I0715-edge-energy.md). Keep the four 16-bit low tails virtual. Split one linearly read base into seven pairs of bits, each appended to another 14-bit word. Investigate the cost of evaluating the missing base, upper bit and step from the seven raw words, and how many functions are needed by affine readers.

Require complete coverage at the same divisor and for every prescribed feasible retention set. Count logical and explicit positions independently, and distinguish auxiliary table functions from the number of inputs that must be shown in range. The lower bound in [I0719](I0719-source-projection.md) is for fixed local decoding and leaves room for [nonlocal tests](I0718-walsh-choice.md).

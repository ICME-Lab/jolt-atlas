---
id: I0577
from: [I0001, I0053, I0266, I0329, I0456, I0535, I0567, I0575, I0576, F3822, F3860, F3861, F3862, O0245, O0250, O0276, E04056, E04057]
keywords: [lossless quantization, signed weight, row offset, column offset, difference constraints, alternating cycle, Akita, model opening, affine zero point, Chebyshev approximation]
---

# What signed width suffices if the two matrix axes have different origins?

The [outlier](I0576-one-weight.md) fits a signed twelve-bit grid after a single offset. Revisit [sparse corrections](I0053-weight-digits.md) and the [digit layout](I0535-level-model.md) with one public integer per row and per column. The inference grid, projections and tie handling have to be exact throughout. A projection of an additive offset costs one-dimensional sums at the reader if the offsets are public. It also discloses information and must be authenticated in the registration.

## A finite integer criterion

Write Wᵢⱼ = Bᵢⱼ + aᵢ − tⱼ. Seek L ≤ Bᵢⱼ ≤ U, for example L = −2^(b−1) and U = 2^(b−1)−1. On a given column j the constraints are

    aᵢ + L − Wᵢⱼ ≤ tⱼ ≤ aᵢ + U − Wᵢⱼ.

Compare every lower bound to every upper bound. The induced directed edge i → k through j has cost Wₖⱼ−Wᵢⱼ+U−L and requires aₖ ≤ aᵢ + cost. A negative closed walk rules out the interval. Conversely use minimum path costs from any row for a and the least upper endpoint on each column for t. Integer edges keep these choices integral. This is a special case of [difference constraints](https://ocw.mit.edu/courses/6-046j-design-and-analysis-of-algorithms-spring-2015/312f4a419009b58f8147b75975db4347_MIT6_046JS15_lec11.pdf#page=6). The alternating sum on a closed path also occurs in [Diliberto and Straus, Theorem 1](https://msp.org/pjm/1951/1-2/pjm-v1-n2-p04-p.pdf) for approximation by sums of univariate functions. Here the domain is finite and the desired endpoints are signed integers.

Work on the bipartite graph directly. Its two edges per cell have costs Wᵢⱼ−L from column to row and U−Wᵢⱼ in reverse. Each failed test can exhibit actual matrix indices. If allowing point corrections, an inconsistent cycle must meet one. Pairwise cell-disjoint cycles give a lower bound on the count. Do not infer a minimum from an arbitrary repair.

## Physical use

At row weights p and channel weights c, add

    (Σᵢ pᵢ aᵢ)(Σⱼ cⱼ) − (Σᵢ pᵢ)(Σⱼ cⱼ tⱼ)

to the projected short matrix. Do the corresponding correction already at each partial used outside the PCS. Only B enters its own commitment, digit decomposition and response. Include padding or mask the physical block explicitly. A uniform change to both potentials preserves B. This can make one commonly used integer vanish. If a committed alphabet or its actual balanced digit range is narrower, use the intersection. Do not alter the field's logical interpretation of a signed number.

Compare zero offset, one constant, either single axis and both axes. Count slots, nonzero offsets, stored bytes, public leakage, extra applications, exceptional cells and native Akita schedules before drawing any conclusion about proving time. Keep the fixed workload and use the CUDA path for an actual ranking.

[F3868–F3872](../Akita/AxisOffsets.lean) and the [axiom audit](../../bench/akita-opening-chain/results/axis-offsets/axioms.log) give the integer path criterion and the field correction for arbitrary directions. The measurements also need to check the actual signed grids and the links between opened values and their logical uses.

[The finite screen](../observations/O0277-axis-offsets.md) certifies every minimum on 373 blocks. The largest opportunities by dense count are the embedding and the base Down blocks. Direct point corrections frequently use fewer terms. Check whether combining the two reduces both costs at a common physical width.

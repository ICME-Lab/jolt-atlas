---
id: I0663
from: [I0001, I0458, I0658, I0659, I0661, I0662, F0058, F3138, F3139, F3140, F4512, F4528, F4533, E04705, E04709, E04718]
keywords: [asymmetric lift, interval cover, quotient only, padded digits, biased rounding, high word, independent remainder, power of two table]
---

# Does forgetting the remainder allow a wider independent digit table?

[The earlier signed certificate](I0458-signed-gate.md) permitted a 64-bit candidate even though the modulus is less than 2⁶⁴. It used a bound on the true integer together with asymmetric endpoint checks. [The new deletion criterion](I0661-reading-classes.md) can determine only the final quotient. Where do the two arguments meet?

Take a true integer x in [L,U]. Independently range-check a high digit y in [J,J+M) and a low digit l in [0,D), with D positive. For bias b write the candidate z=yD+l−b. The binding comparison is a congruence modulo p. Both digits are integers and the interval for x must be known independently of this congruence. No tests on the relationship of y and l are assumed. Require coverage of every integer x in the interval.

1. Characterize exactly when all pairs with equal residues have x=z.
2. If only y is consumed, ask when y=floor((x+b)/D) even though l may be wrong.
3. For fixed M,D,p and bias, give an interval test for choosing J in setup. If the test fails, making the same two ranges into a joint table or using a tighter input domain changes the assumptions.

## Exact tests

[F4538–F4544](../Akita/PaddedWords.lean) answer all three questions. Put C=JD−b and E=(J+M)D−b−1. For nonempty [L,U] inside [C,E], full recovery is equivalent to

    U−C < p,    E−L < p.

Each failed inequality supplies an endpoint with an alias exactly one period away. The high-only condition is equivalent to the same pair of inequalities or M=1. If D≤p, two congruent integers in one bucket coincide. If p≤D, every bucket contains a representative of every residue. Consequently, merely hiding the low digit has no further benefit in this particular table layout. A joint digit restriction, a different consumer or a promise about holes in the true domain can change that conclusion.

For coverage and full recovery together, the allowed origins satisfy

    max(floor((U+b)/D)+1−M, floor((U+b−p)/D)+1) ≤ J
    J ≤ min(floor((L+b)/D), floor((L+b+p)/D)−M).

The lower bucket endpoint J and the exclusive upper endpoint J+M can also be read as two independent interval conditions. A common layout for several consumers must satisfy every condition with the same origin.

[Four Lean checks](../analysis/transfer/Origins.lean) instantiate the test. For [F3139](../Akita/SignedGate.lean), the entire range of allowed origins at width 2³² is [−2844882558,−2365016296]. The old −2415919104 works. No origin works at width 2³¹. For [the quadratic example](I0662-quotient-correction.md) at p=307, D=512, b=256, J=10 and M=1, the high digit is unique while 4998 and 5305 collide. Run `lake env lean -DwarningAsError=true analysis/transfer/Origins.lean` from the research directory after building.

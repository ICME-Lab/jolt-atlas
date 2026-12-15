---
id: I0283
from: [I0001, I0020, I0266, I0267, I0268, F1737, F1749, F1750, F1752, F1753, O0110, E02179, E02180, E02181, E02322, E02323, E02324, E02325]
keywords: [quantized division, bounded integer, Diophantine equation, two range tests, exact interval, stride, divisibility, lower bound]
---

# Is the stride in the shared division proof necessary?

In [the two-read method](I0268-interval-stride.md), a variable denominator M is the width of the exact integer interval for a correct rounded output. Each admitted digit lies in [0,B). The prover needs one independently committed word per coordinate. A row coefficient scales one digit, with fewer high starts available at larger strides. Could two general affine tests avoid this restriction?

## A necessary divisibility

Let B>0, a≥b>0 and S>0 be integers. Accept x if two integers h,r in [0,B) satisfy

    a h + b r = S x + c.

After eliminating one shared field word, a pair of affine reads with a valid integer lift can have this form. Negative digit coefficients can be reflected by complementing the corresponding digit and changing c. A proof relying only on a congruence, a restricted set of attainable x or another nonlinear check is a different question. The [classical Frobenius problem](https://www.renyi.hu/~p_erdos/1972-06.pdf#page=1) concerns representability by nonnegative combinations. Here both digits are bounded and the sampled progression must have a prescribed left boundary.

Assume every integer in [0,M) is accepted and none in [−B,0) is accepted. If M>3B−2, then b divides S. No exclusion on the right and no coprimality hypothesis are needed.

- Choose any representation for each accepted x in [0,M). Let d be the least positive step with b dividing Sd and e the least step with a dividing Se. A repeat of h makes its index difference a possible step for d. A repeat of r does the same for e. Since M>B both steps are at most B.
- For x<d in this interval, r must be less than Sd/b. Otherwise subtract Sd/b and obtain a representation for the forbidden x−d. For x<e one similarly has h<Se/a. In the first min(d,e) positions both digits are separately distinct. If d≤e then d distinct r values fit below Sd/b, forcing b≤S. If e≤d then a≤S gives the same conclusion.
- If b does not divide S then d≥2. In the first d positions the distinct h values span at least d−1. Use the equations at the largest and smallest h and the proved bound on r. This gives a(d−1)≤S(d−1)+Sd−b. Since (S−b)(d−2)≥0 it follows that a+b≤3S.
- The endpoints give S(M−1)≤(a+b)(B−1), a contradiction.

With B=65536 the result applies above M=196606, including a long part of the [previous search](../observations/O0110-interval-stride.md). That search also includes the much shorter Q10 widths, for which the same conclusion does not follow.

## Relation to the earlier construction

Write S=bt and suppose a and b are coprime. From a representation of zero take u=h₀ mod b and δ=a⌊h₀/b⌋+r₀. Then c=au+bδ. The earlier recovery lemma gives exactly

    h=bk+u,   0≤k≤q=⌊(B−1−u)/b⌋,
    r=tx+δ−ak,   0≤r<B.

If a≤B the blocks overlap or touch. Excluding −1 implies δ<t, and an exact upper endpoint is precisely the earlier band condition. For a>B some gaps might never be sampled. For example 10h+r=2x with B=9 represents exactly 0≤x<45. It uses h=⌊x/5⌋, r=2(x mod 5). Consecutive inputs changing k force a<B+t. Such a change occurs somewhere on a run of more than B consecutive x because a fixed k would require more than B distinct low digits. Do not infer that the earlier finite search exhausted all encodings or minimized the cost of checking the row parameters.

## The leading constant

For odd S≥3 take a=3S−4, b=2, B=3S+3, c=2(S−1) and M=9S−3=3B−12. No x below −1 can occur. At −1 the right side S−2 is odd and smaller than a, so there is no solution. Reflecting both digits reflects x to M−1−x. For x=2y or 2y+1 use h=2k or 2k+1 and r=Sy+δ−ak with δ=S−1 or 1 respectively. The earlier overlapping intervals for 0≤k≤B/2−1 cover the whole required range in each case. Thus b need not divide S at widths arbitrarily close to 3B in relative terms. The optimal finite additive constant is open.

[F1929–F1941](../Akita/DigitObstruction.lean) and the [axiom audit](../../bench/akita-opening-chain/results/digit-obstruction/axioms.log) cover the obstruction, reduction to the stride form, asymptotic example and skipped gaps. Applying them to an LLM requires the actual integer lifts. They constrain one affine construction with a common digit alphabet. They do not establish a minimum number of lookups or committed words for arbitrary rounding proofs.

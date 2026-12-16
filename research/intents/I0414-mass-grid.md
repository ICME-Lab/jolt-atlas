---
id: I0414
from: [I0001, I0150, I0267, I0268, I0283, I0285, I0327, I0347, I0349, I0357, I0406, O0136, O0138, F0058, F1749, F1753, F1755, F1758, F1759, F2426, F2436, E02841, E02856, E02858, E02859, E02860, E02861, E02862, E02864, E02865]
keywords: [Softmax, integer attention, denominator quantization, normalization, odd stride, virtual remainder, diagonal correction, Akita]
---

# Which attention rule keeps two small tests at a wider exponential precision?

In [O0138](../observations/O0138-grid-operators.md), increasing the peak of the rounded exponential table mattered more than reducing the spacing. [I-BERT](https://arxiv.org/abs/2101.01321) and [ITA](https://arxiv.org/abs/2307.03493) give precedents for integer Softmax. Consider choosing the integer function to give a simple [two-read certificate](I0268-interval-stride.md) whose cost changes slowly as precision increases. This changes the model being proved. The comparison to BF16 and the exact unadjusted average both matter.

## A deterministic mass grid

Let B=65536. For one active attention row with at most 4096 keys take integer weights Eⱼ in [0,B], attaining B at a maximum. Fix a visible anchor by the model rule, here the diagonal. Define Z=Σ Eⱼ and N=Σ Eⱼ Vⱼ for one value coordinate, with diagonal value v. Thus B≤Z≤2²⁸. Compute in this order.

1. Choose the least n among 2,4,…,8192 with Z≤1+(B−1)n. Set m=n/2, t=B/n and q=n−1.
2. Set c=⌊(Z−B+q−1)/(2q)⌋, C=2c+1 and M=B+Cq. This is the least positive odd C with M≥Z. Put d=M−Z. Then 0≤d<2q, C≤B−1 and M is odd.
3. Add d to the weight of the anchor. The new numerator is N′=N+d v and the output is o=⌊(2N′+M)/(2M)⌋. Use the same d for every value channel in the row.

The update preserves constants and a convex average. Before rounding,

    |N′/M − N/Z| = (d/M)|v − N/Z| ≤ (4/65535)·(max V − min V).

Indeed 65535 n≤2Z and d<2(n−1). The coefficient is about 0.00006104. For example a channel whose span is at most 16383 input units moves by less than one such unit before rounding. It may cross a rounding boundary. No bound on the resulting logits or on the error from rounding E is implied. Different masks need their own deterministic visible anchor. For contexts above 4096 either extend the band table and check the lifts or change the model policy.

## Exact quotient

Let x=N′+(M−1)/2−Mo. Supply one early word k. Check h=tk and r=x−Ck in [0,B). These are virtual field expressions. The ordinary integer k ranges from zero through q, with the last k clipped to q. Each low interval has width B and adjacent starts differ by C≤B. The union is exactly [0,M).

To justify this argument for arbitrary field advice, first eliminate k and lift t(x−r)=Ch. Although M can be large, tM≤B². With |Vⱼ|, |o|≤2²³, the adjusted aggregate satisfies |N′|≤M·2²³. The two scaled value terms have magnitudes at most 2⁵⁵ each. The lift in F2757 uses the prime 2⁶⁴−59. As t divides B and C is odd, Bézout recovers an integer k. This is the same mechanism as [F1753](../Akita/IntervalStride.lean) with a simpler admissible width. Storage in an Akita signed word does not replace the two tests.

For each row check the following six typed occurrences. The exponent lookup must bind the same Z. All expressions refer to the actual sum before adding the anchor weight.

| Count | Key | Allowed values |
|---:|---|---|
| 1 | (m,t,f) | m=2ʲ for 0≤j≤12, t=32768/m, f=1 when m=1 and zero otherwise |
| 1 | c | [0,32768) |
| 2 | a and b with a+B b=Z−2−65535m+f | [0,B) |
| 2 | d=M−Z and e=2q−1−d | [0,B) |

The first slack enforces the strict lower threshold unless m=1. The upper threshold follows from the bound on c and d≥0. The lower slack is strictly below 2²⁸, and both remaining slacks fit because 2q≤16382. F2760 checks the field lift. In the honest direction split the lower slack at radix B and use ordinary quotient clipping in each channel. In the two-digit channel relation the inverse of two in the field represents the exact integer (M−1)/2, as M is always odd.

## A single direction for the pairs

For a channel projection of mass b write Vⱼ, v, o and k for projected values. Combine low and high expressions with weights A and H. Let U be the coefficient of Z from the row tests. [F2759](../Akita/MassGrid.lean) gives

    A(2N′+(M−1)b−2Mo−2Ck)+Htk+UZ
    = Σ Eⱼ [2A(Vⱼ−v)+U] + A[M(2(v−o)+b)−b−2Ck]+Htk.

One projected exponential read suffices for this part. It still requires the anchor read, authentication of the physical values, and an independent maximum argument. The difference Vⱼ−v is a row subtraction after projection. It does not require a new private scaling factor per pair.

With R rows and L output coordinates in total, a logical layout has 2L+6R occurrences and L+5R early signed words. Store k and the row fields m,t,f,c,a using known offsets as needed. Derive b,d,e. The product M(v−o) is cubic since M depends on c and m. Two extra early words per row can instead encode M, enforcing their combined linear value once against B+Cq and using that combination throughout. This leaves quadratic terms. Tuple compression needs its usual binding and error analysis. Price the small tables, the typed and ordinary counts, terminal reads, polynomial reductions, padding and commitments as in [I0357](I0357-round-frontier.md). A table sized by the actual largest denominator can favor a different construction. An exponent committed explicitly as an extra word on each causal pair would change the cost again.

[F2750–F2761](../Akita/MassGrid.lean) and the [axiom audit](../../bench/akita-opening-chain/results/mass-grid/axioms.log) cover the grid, perturbation, lifts and projection. These are conditional on authenticated prerequisites, including score computation, value bounds, masking and high precision exponent labels. They do not establish a complete protocol or imply a wall-clock gain.

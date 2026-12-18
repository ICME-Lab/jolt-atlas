---
id: I0766
from: [I0001, I0126, I0199, I0289, I0732, I0740, I0764, F0049, F5509, F5679, O0410, E05411]
keywords: [quadratic extension, bilinear rank, three products, carry chain, internal basis, canonical wire, H100]
---

# Can three wide products feed the two existing reductions?

The [O0410 controls](../observations/O0410-weighted-grid.md) changed the integer multiply and adds while retaining four wide products per extension multiplication. The old [I0126](I0126-square-charts.md) already discussed rank three. A textbook recombination can require a three-term signed sum. Keep each of the two well-tested 129-bit unsigned reductions, and share one exact wide product.

## Two rank-three controls

For the present basis u²=2, form P=a(c+d), Q=(2b−a)d and R=(b−a)c, reducing their inputs canonically before widening. The answer has components P+Q and P+R. This uses three input additions or subtractions and two calls of F5509.

Now take p=2⁶⁴−59, λ=7746985724293740156 and v=(λu−1)/2. Since 2λ²=5 modulo p, v²=1−v. Here P=ac, Q=bd and R=(a−b)(d−c) give (P+Q,P+R). This saves one pre-addition. Products of base scalars with extension values retain their existing two independent coordinates. Test register lifetimes, throughput and end-to-end latency on the target device. A smaller multiplication count is only a reason to measure.

## Preserve external coordinates

Writing β=1/λ, convert a+b u to (a+β b)+(2β b)v. Convert A+Bv back to (A−B/2)+(λ B/2)u. One multiplication per direction suffices with an exact modular half. The base field is fixed. The original key marker u has internal coordinates (β,2β). Conjugation sends (A,B) to (A−B,−B), with norm A(A−B)−B².

Keep the original byte representation for every draw, packet field, challenge binding, public hash and histogram digit. Wire tests must include unaligned starts, the ordinary and marked poles, packed key coordinates, all exceptional values, paired requests and the separate native query. Encoding a late histogram after it has been split into signed words would change the meaning of its opening. A complete replacement does not require changing the native implementation. Compare against the original-basis rank-three control under this same boundary.

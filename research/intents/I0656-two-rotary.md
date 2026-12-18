---
id: I0656
from: [I0414, I0419, I0619, I0648, I0650, F2757, F2808, F2809, F2811, F4130, F4147, F4149, F4211, F4213, F4214, F4216, F4217, F4218, O0326, O0353, O0354, E04415, E04669, E04671]
keywords: [Qwen3-4B-Instruct-2507, rotary embedding, hidden denominator, odd stride, dyadic band, high digit, virtual guard, quadratic contraction, exact division]
---

# Can a hidden head recover the older two-query rotary remainder?

In [the hidden head](I0619-dyadic-head.md) the rotation uses a signed output o, a high digit, its guard and a virtual low word. In [the earlier directory](I0419-root-grid.md) a scaled high digit already implied the guard by divisibility, but the low-divisor case needed separate treatment. Keep the hidden root, including s=[direct] and z=sd. Retain just one auxiliary physical word A and use these two ordinary range queries in addition to the signed o.

    B = 65536
    c = 2b+1−s
    R = N+(d−1+s)/2−do
    U = A+s(N−A)+z/2−zo
    L = R−(d−B+c−z+sB)A/B+sB−z

For direct rows d is even, c=0 and the two words are R and R+B−d. An arbitrary A disappears. On an interior row d=B+cq, q+1 is a power of two and c is odd. U=A. With t=B/(q+1), the second equation is t(R−L)=cU. Lift before claiming t divides U. Then the true high digit is U/t and belongs to [0,q]. The signed output check and an independently proved bound on the numerator matter. Prove both branches at the existing hidden row certificate and derive the bounds for 4B, preserving the integer result including ties.

Contract both query weights on the common 128-channel basis. The term multiplying A spreads to several row factors. Account for any changed row products, transcript and terminal projection. The saved range occurrences do not directly reduce the early source count. Also ask whether a smaller range tree threshold, public packing or a new shared alphabet changes the payoff on the [0.6B device baseline](../observations/O0347-weighted-terminal.md) and on 4B.

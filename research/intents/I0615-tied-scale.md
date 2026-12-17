---
id: I0615
from: [I0001, I0485, I0563, I0608, I0609, I0614, F3039, F3301, F3303, F3777, F3802, F4091, F4100, F4170, F4171, F4172, O0313, O0319, E04374, E04375, E04376]
keywords: [Qwen3-4B-Instruct-2507, Qwen3.5-0.8B, tied vocabulary, auxiliary input, score displacement, signed byte, nonnegative lift, precision]
---

# Can the final read accommodate finer tied weights without widening the proof?

Changing a tied embedding changes the inference on both sides. A different auxiliary comparison row can shift the proof cost independently. Start with the [earlier normalized direction](I0608-squared-radius.md) at Q10 and [final read](I0614-final-read.md). Allow arbitrary widths through 2560, including carries. Change the weight grid independently of the gain. There are three separate issues.

1. For H satisfying the integer tangent and g the registered gain, bound Y=gH by a radius A. Given a coarse radius M and integer e with n ≤ 4e², a positive step s with A ≤ (M−e)s should permit coordinate rounding to C with norm ≤ M and residual norm ≤ es.
2. A verifier can accept any C in the signed plane with those two measured bounds. Recover its reported norm before the distance. The distance has the same nonnegative interpretation on both sides of the field equality. Can this retain the full prime interval?
3. For exact score unit U, fixed leader raw score a and embedding radius R, use T=RN(a/U)U−U/2−1. Test every word via floor(T/s)−eRᵢ−Wᵢ·C. How much can R increase before a signed byte times 65536 plus a virtual word ceases to suffice? Use the exact score on the true Y for each exceptional edge. The auxiliary predicate cannot set the ordered output.

The [pinned sample](../../bench/akita-opening-chain/results/qwen35-transfer/tied-gains.csv) suggests a shared Q10 gain envelope and different embedding budgets. Separate a mathematical bound for a registered radius from evidence about selected weights, the number of exceptional comparisons, score quality and actual proving time. Moving the step can change the last three in different ways. A fixed number of bytes per correction does not bound the size of its list.

---
id: I0726
from: [I0289, I0619, I0656, I0716, I0725, F2003, F2005, F2006, F4219, F4493, F4495, F4496, E05212]
keywords: [rotary normalization, attention score, hidden divisor, mixed coefficient, product projection, vacant coordinate]
---

# Can every attention product fit in its energy table?

The [two-query rotary rule](I0656-two-rotary.md) operates on signed Q and K heads with 128 channels. There are 360 planes of energies, 288 of causal products and seven products on three planes of scalar head data. Put the latter 21 planes in otherwise vacant K slots. Every position now has one signed input Y with arbitrary public or challenged coefficient a and zero or one second product PQ.

    (Y+zP)(Q+zaY) = YQ + z(PQ+aY²) + z²PaY.

For a query, P is the rotated query and Q the projected prefix of rotated keys. For hidden checks take the factors of F4496 for P and Q. The coefficient a includes the squared head restoration. All inputs are fixed by earlier commitments and challenges. Send three totals before z. Only the linear coefficient contributes to the incoming check. A random linear combination of the two terminal values returns to the same signed trace. Test the fixed-coefficient error and the transposes including two independent range terminals.

Compare the same scheme with explicit tables on the GPU. Packing saves storage and reductions but requires a pass over all incoming products. Consider reuse in other reductions with independent challenged coefficients or strongly asymmetric factors.

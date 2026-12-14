---
id: I0191
from: [I0001, I0081, I0094, I0115, I0118, I0123, I0127, I0130, I0139, I0140, I0177, I0182, I0190, F0227, F0228, F0230, F0231, F0402, F0534, F0535, F0536, F0538, F0605, F0609, F0611, F0613, F0784, F0794, F1079, O0042, O0049]
keywords: [gate planes, MLP, nested sumcheck, panel packing, shared challenges, degree nine, signed shifts, Akita, projection]
---

# Can the gate check return to the remaining six rounds without sending the individual planes?

[O0049](../observations/O0049-gate-planes.md) identifies a large message after the first 18 model coordinates. [FlashProve §11.2](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-2-feed-forward-segment.md) provides the feed-forward precedent. Here the Q10 activation uses piecewise charts on interleaved signed digit tiles. Follow the [fresh linear combination](https://jolt.a16zcrypto.com/how/optimizations/batched-sumcheck.html) and [Akita's transfer from a virtual relation into the next sumcheck](https://layerzero-labs.github.io/akita/how/proving/sumcheck-stages.html). Keep the arithmetic in the application and use the original physical variables for Akita.

## Nonlinear step

Use a piece i = 3t+b for tile t and block b, 21 values Vᵢⱼ and public coefficients for that piece. Send the claimed total G of the gate summands after the existing round 18. Subtract G from the running claim. In a separate sumcheck extend the piece index to its next power of two with zero effective coefficients. Before interpolation multiply each of the 23 range and identity tags by the old weight of its piece. Set that weight to one in the resulting expression. This leaves the Boolean evaluations unchanged and bounds each round polynomial by degree nine via [F0228](../Akita/GateFold.lean). Multiplying two independently extended public weights into a degree-eight test could require degree ten.

At the new point r send the 21 projected values Vⱼ(r). Evaluate the gate polynomial on these and the interpolated public coefficients and check the scalar endpoint. Draw independent lane coefficients ρⱼ only after the projections are fixed. This order is part of the test. The gate polynomial need not be linear in its inputs.

## Connection to the old openings

Let λᵢ be the equality weight of each real piece at r. Use zero values on padded pieces for the new projection. The original signed digit Hₜ(21b+j) at the low point is Vᵢⱼ−4. Thus add

    Σⱼ ρⱼ (Vⱼ(r) − 4 Σᵢ λᵢ)

to the remaining model claim. In each of the six old rounds add the degree-two tensor sum for Hₜ and the public row whose entries are λᵢρⱼ at 21b+j and zero at 63. Use the existing degree-nine sample points and the existing six challenges. At the end transmit one signed evaluation per tile and send exactly these values to the original Akita group. Ignore the spare position in the linear test. An arbitrary value at that position does not change the intended equation. Account for the completeness convention used when producing the signed evaluation. A reshape that simply interchanges the six coordinates with block and lane coordinates fails because 21 is not a power of two.

## Checks

If the gate total is false, the separate sumcheck has to collapse an error or leave a false projected vector. If the total is correct but the original scalar is wrong, a consistent projection carries the old error forward. For an incorrect projection the new scalar error has a nonzero linear coefficient in a fresh lane challenge. The last six rounds may adapt after this challenge. Require fixed true tables, the indicated degree bounds and correct corresponding final openings. Revisit [I0139](I0139-transcript.md) with the modified draw order and state what is excluded.

For 38 panels the candidate sends 1 + 9·9 + 21 + 114 = 217 extension values in place of 7,182. All new prover arithmetic can use the existing 7,182 high values before releasing them. Test all supplied request shapes, mixed wrong witnesses and altered openings. Include the serializer, changed verifier work, additional challenges, new component timings and an independent replay.

F1181–F1195 distinguish a product on Boolean pieces from separate interpolation. F1193 and F1194 count an adaptive discrepancy under the endpoint and consistency hypotheses. For nine new rounds F1195 gives 331 units including the initial allowance. This excludes opening failures and the cost of deriving all challenges noninteractively. See [the formal statements](../Akita/GateProjection.lean) and [the axiom audit](../../bench/akita-opening-chain/results/gate-projection/axioms.log).

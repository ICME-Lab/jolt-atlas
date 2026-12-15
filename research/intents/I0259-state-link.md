---
id: I0259
from: [I0001, I0147, I0155, I0165, I0253, I0254, I0255, I0257, I0258, F0741, F0742, F0751, F1649, F1654, F1668, O0102, O0104, E02117]
keywords: [Maverick, residual state, delayed opening, adjacent layer, adaptive projection, RMSNorm, final normalization, signed lift, Akita]
---

# Can one layer of delay enforce every residual boundary?

The [conditional decision](../observations/O0104-last-decision.md) refers to a bounded vector, independent of the incoming state. The reference uses the residual after the 48th block at position 1,023. The first step is consistency of all states. This still leaves the problem of deriving each of the local operands from the right state.

## Ordered commitments

Let Xᵢ be the incoming state at layer i. Let Oᵢ and Dᵢ be the already committed rounded increments for the attention output and the down projection. The mid and outgoing states are Xᵢ + Oᵢ and Xᵢ + Oᵢ + Dᵢ. The two adjacent layers must describe the same boundary. A single random projection chosen before the second commitment would let the next state adapt within its kernel. For example, with two weights a and b, adding (b,−a) preserves the projection.

Bind both registrations in order before drawing a common ten-coordinate feature point, a ten-coordinate time point and five independent piece weights. A discrepancy between fixed tables with five pieces incurs at most 21 units of polynomial degree. Take one claimed scalar per slot and boundary. Include it in the initial transcript of both layers. Multiply the incoming and outgoing claims by fresh independent coefficients. At every trace terminal the reader derives the same two projections from the committed planes at the existing feature and time point. A public scalar inconsistent with the common value therefore needs an incorrect opening or an error in one of the reductions. The slot and adjacent registrations must be bound before the respective random mixtures.

Keep the preceding signed source through the new layer's commitment and its early reduction. Keep the trace projections, table records and caps of each layer separate. Drain the older pending CPU response before allocating any third signed source, preserving all retry inputs until completion. Use a single catalog, one callback host and up to two unopened registrations. Restore pending work in order. Reject registration or result swaps. The [smallest integral layout](../../bench/akita-opening-chain/results/state-link/geometry.csv) at exactly 158 planes per slot fits 24 slots in 237 polynomials. Check device pressure when the two signed sources are resident together with the routed weights.

## Last row

For a first control, disclose the 5,120 signed 64-bit state entries at the final position. Bind all 40,960 bytes before either the outgoing projection or the head projection. Use time equality at 1,023 and fresh feature and piece weights. Apply the exact [reference norm](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md#5-the-norm) with MF = 43, KF = 32 and epsF = 53,687 from this specific registration. Use arbitrary precision to check the 78-bit sum, integer square root and reciprocal. Include the five signed-byte range and the accepted quotient range of the measured implementation. Require equality of the old 13-coordinate projected head input with this public result, padded with zeros to 8,192. The 5,120 output projection weights already occur in [the decision experiment](I0257-last-decision.md).

The left endpoint should be authenticated against the input tokens and registered integer embedding. The head uses a separate matrix. Its logical connection to the chosen tokens depends on all intermediate operations. A field identity between adjacent states alone proves no range on individual limbs. Spell out sufficient integer bounds separately. The public last row need not remain a feature of a more complete protocol.

## Controls

Check changed adjacent scalars on either side, a fictitious shared value, swapped registrations and reorderings, endpoint padding and a changed final state that gives the same rounded vector. Require agreement with every previous prediction and route. Report the delay, retained memory, increased opening and communication costs, including any extra group for the left endpoint.

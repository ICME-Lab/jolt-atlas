---
id: I0239
from: [I0001, I0142, I0155, I0170, I0227, I0230, I0235, I0236, F0605, F0634, F0745, F1590]
keywords: [Maverick, routed expert, local trace, affine sumcheck, terminal reads, omitted evaluation, time and feature axes]
---

# Can the model reduction continue directly into one slot's trace?

The [product experiment](I0235-integer-products.md) trusts one aggregate A and 52 projected inputs V per recipient. In a real proof A comes from the outputs before the shift and V from the inputs of those same products. The verifier needs the final dot product with the authenticated model values Y. It need not recover every V.

Fix the relevant trace, including all routed choices, before the destination, row and time challenges. Send g(0) and g(2) in each quadratic column round. With incoming claim z, the missing sample is z−g(0). At r the next claim is affine in z with coefficient r(2−r). Process the entire column transcript with an initial value of zero and call the result D. Write B for the product of these coefficients. The actual terminal condition is

    D = Σ_f Y_f V_f − B A.

No division by B is needed, even when a challenge is 0 or 2. This is the original [sumcheck](https://jolt.a16zcrypto.com/how/appendix/sumcheck.html) equation with an unresolved starting value. Use each slot's local messages and the common challenge history. Peers do not supply the slot's input. The common model reads must eventually open to the registered weights.

## A common address space

All input widths are multiples of 1,024. Split into 1,024-feature planes. For any one folded input, its column equality weight factors into a low feature coordinate and a known slab weight. The feature bits occupy rounds 0–2 and 8–14 in [I0230](I0230-single-root.md). With existing expert-major order, a slab's remaining coefficient may depend on the expert, layer and plane, even on which family contains it. At Boolean time t evaluate this fixed table at the seven bits of the selected expert. Keep the [integer input](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md#7-feed-forward) after its prescribed rounding. Use the product of the two selected down factors instead of committing another wide tensor. Include shared down with the same destination. Count a router or final partial output once with zero padding. Represent the head at a single time with a separate public time selector.

Now sum over ten low feature coordinates and ten time coordinates. Each term in A uses a row equality weight and one raw output, or an affine reconstruction from a quotient and remainder. A term on the input side uses a low equality weight and at most two multilinear factors. Its coefficient depends on time, including the expert choice. Thus a degree-three feature pass followed by a degree-ten time pass suffices if the seven routing bits are already authentic multilinear reads and every other stated factor has the promised degree. The time degree counts one public time factor, seven selector bits and up to two local factors. Interpolate the selector table as a polynomial in those bits. At a non-Boolean time, this composition need not be the multilinear extension of the composed Boolean table.

Check this reduction independently of the model prover. Compare the terminal requirements and work with disclosing routes, padded one-hot selectors and reordered slabs. Coming to a common trace point does not authenticate its contents. Charge the reads and prove the routing, rounding, bounds, nonlinear operations, embedding and output rule separately.

## Conditional result

[F1593–F1600](../Akita/TraceInputs.lean) prove the deferred claim identity for adaptive trees, the lookup at Boolean addresses, the selector degree in one time variable and a composed bound. For a fixed false slot and at most 24 residual coordinates the numerator is at most 24 + 2 + 40 + 30 + 100 = 196. This covers blocks of at most sixteen layers when ten time and ten row bits are present. The 48-layer single-point diagnostic with six layer bits would require a larger numerator. The result assumes true terminal values and honest degree bounds for the local discrepancies. It does not convert the diagnostic data into an authenticated trace.

---
id: I0247
from: [I0001, I0174, I0230, I0239, I0243, I0245, I0246, O0089, O0090, O0093, E02032]
keywords: [partial sumcheck, public transpose, rotary embedding, time projection, checkpoint, single pass, Akita]
---

# Can seven row draws replace the second Maverick inference?

[I0246](I0246-shift-opening.md) changes all ten time bits after the first inference. The [transpose](I0243-virtual-low.md) mixes time with only the seven low row bits. Stop the quadratic sumcheck after those seven bits. At the new row r, write u(i) for its Boolean interpolation weights and let a(i) and b(t) be the original row and time weights. Define

    α = Σ_i u(i) a(i)
    w(t) = b(t) Σ_i u(i) [a(i) C(t,i/2) + (−1)^i a(i xor 1) S(t,i/2)].

Here the pair index uses integer division. This leaves the sum over Boolean times of α b(t) U(r,t) + w(t) V(r,t). A public time vector at this stage need not be an equality vector. Factor the same model matrix out of the time sum. Its row point stays common to every product. Use the existing column sumcheck on the resulting input vectors. The scalar on all routed gate and up terms is still common. The 52 final input reads will need a local proof accepting the new public weights. Check that [I0239](I0239-trace-inputs.md) can charge them at unchanged degree.

Produce the ordinary projections while the first inference is in flight. For rotated Q and K retain one normalized input per layer, slot and time. [The integer normalization](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md#5-the-norm) clamps each coefficient to ±2,047. It fits signed 16 bits and the two matrices see the same input. Apply w only once it is known and interpolate all low rows at the new r. Check the polynomial for every slot, direct input reads, exact data movement, working space, packet and registration. Include retained storage and the work required by an independent verifier. Compare the timing with the full replay on genuine inference. No choice of deterministic diagnostic point authenticates the initial trace.

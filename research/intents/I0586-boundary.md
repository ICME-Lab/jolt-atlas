---
id: I0586
from: [I0585, I0523, I0529, I0559, O0283, E00017, E00429, E00431, E00432, E04133, E04134]
keywords: [Qwen3-0.6B, hidden state, backward sumcheck, checkpoint, implicit prefix, suffix sum, direction residue, CUDA, time to proof]
---

# How much interlayer state should an Akita GPU author bind?

The original Qwen handoff used an opening carry and one commitment at each layer boundary. Removing an internal boundary then required accounting for repeated nonlinear reads and replay within a segment. The execution order of Akita folds alone did not dictate the direction of the model proof. Revisit this question inside the [complete application](I0585-shipping.md).

The current integer trace has 57 states per time step. Stage zero is the input embedding in fine units. Each attention or FFN block adds a physical unrounded update. The direction grid makes the transition through normalization local.

    X = d H + c U + Lo − floor(d/2)

Both routes bind H and U early, including public high bits of U. They keep all endpoint, no-wrap, range and predecessor checks. No route changes the token policy. The explicit route also binds Lo. Adjacent differences on random stage weights already test all updates together. There are three native groups for the entire request.

## Can one pass of stage coefficients replace a committed digit?

In the implicit route define Lo by the equation above and the chronological prefix, once the model, other coordinates and claimed nonlinear advice are fixed. Collect every early linear read of Lo into L. Bind q = sum L Lo before drawing fresh a and b per row for the energy and cross terms. At a Boolean address the quadratic products are

    Lo (L + b H) + H (a H + b (c U − floor(d/2))).

The target is q plus the tagged norms and crosses. Sumcheck over channel and time shared by all stages gives one Lo value per stage. Check the other three endpoint factors by linear queries on the early H and U planes. Fold the products of public row coefficients and secret operands separately from their factors. Coefficients vanish on padding. At the final point take Lo to extend with zero outside the live time steps.

Sample the stage vector after these endpoint messages. Use this same time and channel point in the joint lookup. At step s read X with the difference of stage weights s and s+1, putting zero after the last. Read the embedding with the first weight and update s with weight s+1. This is the [prefix transpose](I0529-prefix-terminal.md). The sumcheck must have a fixed intended Lo before any probe. This requires all virtual inputs to be functions of earlier bindings, including the exceptional cases. The construction would fail if the free choice of a nonlinear operand could depend on a probe.

## Test

With a shared registration and shape compare committed and implicit Lo on the same H100. Report total prompt-to-packet latency, the critical challenge dependencies, native setup and warm commitment/opening costs, device memory, transfers, communication and CPU verification. Compare fixed reports and try malformed endpoints. At 1024 positions the nominal difference is 57 × 2²⁰ × 2 bytes. It changes the early group size and its native schedule. It does not remove a native opening. Also charge the work of materializing Lo for the product and range checks. A reduction in slots alone cannot pick the faster route.

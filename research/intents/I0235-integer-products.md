---
id: I0235
from: [I0001, I0225, I0227, I0230, I0234, O0077, O0082, O0085, F1553, F1559, F1562, F1563, F1570, E01966, E01967]
keywords: [Maverick, integer inference, projected product, routed MoE, common point, trace authentication, shared down projection, conditional verification]
---

# Can the full model opening agree with the raw products of each integer request?

For each slot s use the [tagged equation](I0227-model-inputs.md) at the dimensions of the [shared root](I0230-single-root.md). Write a for 1,024 row equality weights, b for 1,024 time equality weights, λ for the first 48 of 64 layer equality weights and θ for independent destination-piece tags. Derive them from the registered model and ordered public request digests for the diagnostic. For a tile with input X and pre-shift output Z, accumulate the claim

    Aₛ = Σ λ(layer) θ(destination, piece) b(time) a(row) Zₛ(layer,time,piece,row).

For the vocabulary head, a single selected time and layer have unit weight. Include the partial vocabulary and router pieces with zeros outside their rows. Use the raw query and key products before rotary mixing. Include the gate and up products before shifting, the router before rounding, and the routed gate and up inputs after the router scale and rounding. Project both down contributions with identical destination tags. The observation covers raw sums. A second proof must check their use by the later integer computation.

For each routed expert, apply the actual mask before summing b(time) times that input. Assign λ to these local sums. Apply the gate and up tags to the corresponding model reads. Do likewise for the five routed down pieces. For the singleton polynomials, multiply each local sum by its layer and destination weights. No layer mixing crosses the model evaluation. Compare all 24 claims to a separate inner product over these 52 vectors. Retain all inputs to check the final 52 evaluations per slot by a direct equality contraction. Require the ordinary Akita opening at the final point and verify an isolated packet against the independently supplied claim and 52 local reads.

The claim and reads are trusted trace boundaries in this test. Their source is measured and cross-checked but unauthenticated. In particular, the diagnostic weights can be known before inference. The interactive estimate in F1570 assumes fixed residuals before the corresponding draws. Applying it to a real proof will require binding the trace and checking adversarial adaptivity, exact integer operations, the input, embedding and final prediction. No noninteractive security claim follows.

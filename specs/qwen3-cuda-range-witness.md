# Qwen3 CUDA range witness

The Q10 Qwen3 layer carries the verified signed range of its output across its Akita hidden-state commitment. The next layer can omit a second decomposition when the immediately preceding output uses the same commitment and its verified signed range is contained in the next input range. Initial inputs and inputs with a tighter range still have their own decomposition.

RMSNorm keeps the existing row statistics and reciprocal. It computes the final value with one rounded division of the product of the input, reciprocal and gain. The divisor is 2^26. The relation binds the three multiplicands and an unsigned 26-bit remainder along with the signed output. Its sumcheck uses degree four after multiplication by an equality factor. The remaining quadratic equations keep their existing prover and verifier paths. Because the rounding moved, old model reductions must be regenerated.

The no-wrap bound uses the relation between the input and the row statistics. If the root is the integer square root of the scaled mean plus positive epsilon, then the magnitude of any entry divided by the root is bounded by the square root of the row width divided by 32. The bound on the rounded reciprocal, signed gain and output then gives a public upper bound on the entire integer equation. The layout checks this against the fp64 margin.

Shout takes the same selector keys and weights. Public indexed contributions identify the tiles that need scatter and must be initialized before the histogram. For other tiles, the histogram calculates the regular coefficient and saves it for the later row rounds. The histogram output and sumcheck transcript use the same polynomial as the prefilled path. The component fixture exercises both tile types and compares the full proof bytes.

SiLU uses one unsigned overflow magnitude per gate input. If it is nonzero,
the table address must be either endpoint. The address selects the sign of
the overflow for reconstructing the unclipped input and contributes the
overflow to the activation only at the upper endpoint. Clearing the public
denominators gives the cubic proof relation. The public table and the
computed integer activation keep their existing values.

In the virtual projection mode, Q, K, V, gate and up retain their computed
values in prover memory. Their 10-bit remainders stay in Shout. Consumer
claims are mixed into a single evaluation per projection by a degree-two
sumcheck on the output matrix. Each output row is padded independently to
keep the new evaluation separable into a token point and an output-channel
point. The prover uses those points in the existing batched matrix
contraction to tie the result to the authenticated input, weights and
remainder. The verifier checks the public claim weights and the quotient
evaluation consistently across the two reductions.

CUDA chain export and verification enable this mode with
`QWEN_VIRTUAL_PROJECTIONS=1` after checking the exact checkpoint weights.
The bound uses the proved RMS statistics and the gain-weighted Euclidean
norm of each weight row. Both the normalization and projection rounding
errors enter the bound. Certification rejects weights for which the
omitted signed output bounds do not follow. Re-export the chain artifacts
when changing the mode. Existing schedules still require nonempty selector
shards, so a smaller logical input can require a different schedule.

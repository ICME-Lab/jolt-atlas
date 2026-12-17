---
id: I0600
from: [I0599, I0195, I0206, F0534, F1191, F1230, F1396, F3886, F3912, E04249, E04250]
keywords: [first false root, stopping time, sumcheck, soundness, GKR, conditional probability, affine batching, adaptive prefix]
---

# When can an adaptive forest pay only for its first false root?

The [reader](../../qwen3-proof/src/gkr.rs) receives one pair of claimed roots and completes its descent before seeing the next pair. Conditioning on every claimed root before bounding the first descent can reveal its random tape. The older [cut method](I0206-cut-path.md) priced a different tree with retained children. The present experiment has three coefficients per round and separate final factors for fractions.

Take a uniform finite verifier tape, fixing the prover strategy including its private randomness. Select the first root pair differing from the true pair computed from the already fixed sources and the public poles. Permit a separate outcome for no such pair. At the instant of selection the entire remaining tape must still be uniform. Prove a maximum over the prices for individual selections even when their prefixes are of different lengths. If an unequal root survives its descent, its endpoint discrepancy must reach a list frozen before the affine tags. Check this separately from the polynomial tests for the poles and from the consistency of final reads.

Can the same method select a false application branch before any of its random challenges? What needs a sum of prices instead? Distinguish losses of one verifier completion from accumulated oracle queries and from extraction of the sources.

---
id: O0308
from: [I0001, I0599, I0603, O0305, O0307, E04268, E04269, E04271]
keywords: [Akita, Module-SIS, security assumptions, Anthropic, Jolt, Core-SVP, deployment, classical ROM]
---

# What the public lattice assessment covers

[Anthropic released four papers and Lean formalizations](https://github.com/anthropics/formal-math/tree/main/lattices) on [November 30](https://github.com/anthropics/formal-math/commits/main/lattices/). The [first paper](https://github.com/anthropics/formal-math/blob/main/lattices/papers/01-quasi-polynomial-quantum-algorithms.pdf), §13.5, Theorem D explicitly treats Module-SIS. Its abstract describes an asymptotic quantum result and cautions against reading practical costs on the cited standardized parameter sets into it. A theorem about ordinary SIS in another paper does not automatically transfer to the specific structured matrices used here.

[Justin Thaler's assessment for lattice Jolt](https://a16zfrontier.com/posts/article/anthropic-quantum-lattice-jolt/) names Akita and distinguishes current practical risk from long-term uncertainty about structured lattices. The [December 3 NIST statement](https://www.nist.gov/pqc/nist-statement-implications-recent-research-cryptographic-security) concerns NIST's standards. Neither source supplies an updated numerical security estimate for an Akita schedule.

## What this application pins

The [builder](../../qwen3-proof/build.sh) selects [the December 8 snapshot](https://github.com/LayerZero-Labs/akita/commit/b2a2506e0f3b4f86321106d253c4a8521c434e99). The public API returned [this December 11 snapshot](https://github.com/LayerZero-Labs/akita/tree/b5cd0fb1736bcbfc7ce39d4f96d4a19095471f96) in the comparison. The following six files agreed byte for byte between the snapshots. None contained a mention of Anthropic.

- [README](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/README.md) and [security status](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/intro.md#security-status)
- [Security model](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/security.md), [lattice background](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/foundations/lattices-sis.md) and [binding](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/foundations/pcs-and-binding.md)
- [Transcript grinding](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/specs/transcript-grinding.md)

The written scope matters more than the dates. The 169-bit quantum Core-SVP target is a cost estimate under a specified scalarized ADPS16 model. The published caveats exclude methods exploiting ring or module structure and exclude losses of the security reduction. No revised estimate accounting for the November results was identified in the reviewed material. This says nothing about unpublished reviews.

## Consequence for the 100- and 120-bit goals

Use the [SNARK work comparison](O0312-work-factor.md) and keep four separate entries for an explicit adversary and verification budget.

1. Price the probability of a false algebraic check given authentic tables. Include all applications, native sites, query work, and the chosen random-oracle model. The upstream 128-bit rate is local and classical.
2. Account for replacing the ideal transcript by the implementation and the cost and error of the extractor.
3. Keep a separate computational term for binding of every scheduled matrix at the resources of that reduction. Evaluate it under declared assumptions. A work estimate cannot be inserted as a failure probability by taking its reciprocal.
4. State the deployment scope, including trusted registration, exact integer semantics and the verifier implementation. The public device proof offers no hiding.

The [two-lane sensitivity study](O0307-query-budgets.md) concerns the first two entries. A common setup or binding failure is paid once, without any independence discount. Even a complete classical random-oracle proof would require separate analysis for quantum oracle access. At this point no defensible numerical change to the 169-bit target, or guaranteed 100-bit aggregate lower bound, follows from the sources.

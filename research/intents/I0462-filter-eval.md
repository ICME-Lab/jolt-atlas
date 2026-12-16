---
id: I0462
from: [I0068, I0087, I0272, I0460, I0461, F0108, F1804, F1805, F3155, F3159, F3163, E03269, E03270, E03279, E03280]
keywords: [binary polynomial filters, extension field, fresh point, anchored response, soundness error, conditional count, separable weights]
---

# Can a fresh point replace all coefficient checks?

At the [filter count](I0461-filter-count.md) step an exact response agrees with a full matrix polynomial. A prover can send a short integer list. The verifier binds the list first, then checks one scalar equality with a fresh uniform point z in an extension field E. Fix the original matrix before any filter choices.

## Honest response

For the integer quotient matrix Z, form A=Σᵢ Fᵢ Σⱼ ZᵢⱼGⱼ. Each coefficient is bounded by b Σᵢ ‖Zᵢ‖₁. Its degree for b positive is at most 2b−2. When ‖Wᵢ‖₁ ≤ Lᵢ and tᵢZᵢ=Wᵢ with tᵢ positive, one may take K=b Σᵢ floor(Lᵢ/tᵢ). Its reduction is the original polynomial in the proof field. At z the read is

    Σᵢ Fᵢ(z) Σⱼ Rᵢⱼ Gⱼ(z).

[F3164–F3168](../Akita/FilterEval.lean) give the coefficient bound, degree, reduction and projection, including the degree bound on a false instance.

## Adaptive answers

Fix any strategy returning one short polynomial of degree at most 256 per pair of 129-bit filter families. Ignoring additional constraints can only increase the passing count. If a pair admits more than 256 passing points for that response, interpolation forces complete coefficient agreement over the extension and hence over the original field. F3163 bounds the number of such pairs. F3169–F3170 sum over the remaining fibers at a cost of at most 256 points per pair.

The resulting ideal error is at most 2⁻¹²⁸ + 256/|E| for a single bad band under the [integer hypotheses](I0460-row-divisibility.md). This is about 2⁻¹²⁰ for a quadratic extension of the prime field at 2⁶⁴−59. Selecting two independent points after committing a common answer can shrink the evaluation term. The filter term and all outer protocol errors remain. See the [axiom check](../../bench/akita-opening-chain/results/filter-eval/axioms.log).

The input matrix must already be fixed by the protocol. A production check needs binding, sampling, safe integer encodings, an actual reduction to Akita evaluations, and an error budget for each stage. The row and column vectors depend on z and are generally not multilinear equality weights. Reusing an early direction in a later reduction without independence would change the experiment.

[O0182](../observations/O0182-filter-eval.md) illustrates why the order and lift matter. Replacing an ordered equality by a check whose point comes before the answer increases the passing count from 725 to 1304 in the tiny example.

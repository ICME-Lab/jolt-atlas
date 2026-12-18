---
id: I0661
from: [I0001, I0012, I0016, I0087, I0244, I0442, I0460, I0658, I0660, F0003, F0004, F1611, F2015, F3013, F4519, O0358, E04707, E04709, E04710, E04711, E04712]
keywords: [exact recovery, nonlinear summary, future read, shifted division, quotient alphabet, reachable threshold, Euclidean division, gcd, exact inference]
---

# How much of a hidden integer survives every later rounded read?

The [original question about Fold state](I0012-fold-state.md) asks which readings must survive before a query is known. Apply the same separation argument to a hidden contribution e to an integer layer. Suppose the consumer receives only

    R(q,e) = floor((e+G(q))/D(q)),    D(q)>0.

One fixed bias can be included in e. The domain of q is the set of possible cheap additions and divisor choices. Characterize the smallest information about e that suffices for every q. This is an exact deterministic calculation. It does not permit changing any answer to save work.

## Reachable thresholds

Every read tests integer cuts t=kD(q)−G(q). Two errors are equivalent precisely when they lie on the same side of every such cut, with equality on the upper side. For G(h)=gh over all signed h and a common D, the cuts should be exactly the multiples of c=gcd(g,D). The candidate summary is floor(e/c). Ask whether any pre-query summary, even a nonlinear one, must carry this entire quotient on the allowed inputs. For a restricted query domain the set of cuts can shrink further.

## Consequence for the prover

If a certified interval for e fits in one cell of width c, drop its computation wherever these are its only consumers. The remaining divisor is D/c. A wide interval can still have many fewer classes than raw values. Price the cost of showing class membership. The number of classes alone gives no bound on the cost of proving that a particular witness belongs to one. Compare the [virtual low digit](I0244-aligned-shift.md) and [correlated rounding](I0442-coupled-rounding.md). Here the division and bias already belong to the inference rule.

If the actual hidden value and the query are correlated, using all pairs gives a sufficient test. Any necessity claim must specify which combinations are required. A witness chosen after seeing the query need not retain answers to queries that were never asked.

## Outcome

[F4521–F4528](../Akita/ReadingClasses.lean) prove the cut criterion and the gcd characterization. The family can be replaced by any label with exactly its response fibers. The minimum state alphabet must admit an injection from the attainable labels, and that condition suffices. [F0004](../Akita/Recovery.lean) supplies the lower bound on representatives. For signed h, g=0 yields the original quotient and a coefficient coprime to D forces complete retention of integer e when every h is available.

For any c>0 with G(h)=cH(h) and D=cd, if L≤e≤U and floor(L/c)=floor(U/c)=j then

    floor((e+G(h))/D) = floor((j+H(h))/d).

This implication only needs a common factor. It needs no claim that the remaining terms are independent. The consumer must be specified exactly, including the rounding bias, and its numerator must be defined over integers. Establishing the interval independently of a proposed output is essential.

# Shared-energy Q/K fit on the hybrid gain slices

Use the [plain-gains environment and inputs](../plain-gains/README.md), including the recorded six-unit schedules. Run here

```sh
python3 -B search.py "$GATE_CACHE"
```

[search.py](search.py) starts from the same range-checked BF16 gains. It recomputes each scalar fit and requires the two-role int32 digest to match. Signs are inherited from nonzero scalar-fit entries. Search the ordered box of coefficient magnitudes for each coordinate under the [joint objective](../../../../research/intents/I0429-head-envelope.md). Use a rational target with denominator 2³². Set U to the ceiling of the incumbent maximum error plus one more than the floor of h times the root of half the incumbent energy. Use the checked integer cuts, sort surviving error and energy pairs, and update all tied changes before comparing each complete threshold. Comparisons use integers. Check the minimum against 70-digit Decimal evaluations of all complete thresholds and the incumbent. For two coordinates and C=5 compare against every ordered and reversed pair in each box for two choices of h and six targets including both endpoints.

The [layers](../../results/head-envelope/layers.csv) include the maximum error numerator, sum of squared magnitudes, both signs in the digest and the three terms in exponent units. In [summary](../../results/head-envelope/summary.csv) envelope means the joint bound. The older mean_envelope column remains the sum of the scalar bounds. product_rel removes the unit scaling before pooling. In [cuts](../../results/head-envelope/cuts.csv), pairs precedes per-coordinate dominance pruning and events follows it. The [Lean checks](../../results/head-envelope/axioms.log) address the inequalities. See [O0158](../../../../research/observations/O0158-head-envelope.md) for the interpretation.

# I0551 — three direct planes

Use the pinned checkout, Python 3 and Rust setup of [the earlier two-plane plans](../weak-pairs/README.md). Start with a fresh absolute scratch directory.

```sh
python3 -Bu plan.py "$AKITA" "$WORK/triple-layout"
```

[plan.py](plan.py) generates the planner and reload program from the existing signed-contract runner. It checks all [12 catalogs](../../results/triple-layout/roots.sha256) and compares the six common profiles and prices with the earlier group. The case called four uses four columns with the six-bit source contract. The case called triple packs a triple into one 16-bit column. The [fixed workload](../../results/answer-proof/fixed.csv) determines height multiplicities only.

For source base b with t digits let Z=(1+b+…+b^(t−1)) times the full response diameter. Use D=Z+K·2^(bits−1) for multiplier mass K. At g independent multipliers use E=D·K^(g−1). Check D<q and E(1+q+q²)<P at q=306877, including the prime and square-root tests. The old test uses E+1 as radix. A stationary axis of length positions times ambient/carrier supplies a bit for g=2 on the three-column cases. The check enumerates the permutation on this bit and verifies balanced reach at both endpoints. It assumes the challenge is common across those positions and the physical padding is complete. The [observation](../../../../research/observations/O0254-triple-layout.md) gives the scope.

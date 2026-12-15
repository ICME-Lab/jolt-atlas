# Deferred column projection

[I0239](../../../../research/intents/I0239-trace-inputs.md) needs the difference between two claims on one local trace. The two-column-sample formula works with the existing Lagrange interpolation. The replay uses the previous three-sample message digests and initial anchor to recover the exact archived draws. It then removes the anchor and the value at one from the calculation. Existing packet verification and its trust assumptions are unchanged.

From this directory run the following with Python assertions enabled.

```sh
python3 -B defer.py ../../results/model-opening/h100
```

For each slot compare every intermediate claim, then change the aggregate, each projected input and each retained sample separately by one field unit. Use the same public model values and challenges. The two singular first-round tests force zero and two as challenges. A real protocol would have to bind its new messages, fix the traces before the initial challenges and authenticate every terminal factor.

## Routed plane check

Use a C++17 compiler with 128-bit intermediates, Python and NumPy. Set EXE to a temporary absolute path.

```sh
clang++ -std=c++17 -O3 -Wall -Wextra -Werror plane.cpp -o "$EXE"
python3 -B plane.py "$EXE" ../../results/model-opening/h100
```

Take the gate plane with feature offset 4,096 and a down plane with feature offset 7,168 for the second routed layer. Dispatch uses the stored 1,024 choices from slot 23. A weight slab index is (128 layer + expert) times the input width in slabs plus the selected feature plane. Split the index by 1,024 to obtain a family and its local column weight. This tests the crossing into a second gate family in one trace.

The C++ worker receives four complete 1,024 by 1,024 arrays with synthetic signed values, supplied as canonical extension elements. It computes all round samples except the missing Boolean one. The Python checker uses the independent factorization of the generated tables, an explicit expert-masked sum before folding and a multilinear combination of the seven address reads at the end. A change to each of 20 rounds, eleven terminal cells or the initial claim must fail. The fixed coins test field identities only. Here the input arrays are synthetic, including the output term. No claim is made that the model produced that term.

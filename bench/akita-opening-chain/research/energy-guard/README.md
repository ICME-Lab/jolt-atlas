# Energy guard on all adjacent Q10 states

Use ROOT and the [low-energy setup](../low-energy/README.md). In this directory run

```sh
set -e
mkdir -p ../../results/energy-guard
python3 -Bu scan.py "$ROOT"
```

[The scan](scan.py) reads only the existing state increments and embeddings for this test. It cross-checks the high counts, row peaks, recomposition and full public-bit reference against the [previous records](../../results/low-energy/). For each of 56 edges and every position, first try the two integer square roots with no subtraction. If required, sort the positive charges and subtract them in order. The full direct case is counted even for inputs where no proper prefix works. Mark the union at each endpoint, including the first and last steps. Compare one signed 16-bit transmission per distinct selected low with the earlier upper charge of 41 bits per extra energy plus 16 bits per previously selected low. The rule can alternatively use a sparse range check on these positions.

[Edges](../../results/energy-guard/steps.csv) and [per-request costs](../../results/energy-guard/costs.csv) assume the [preliminary bound](../../../../research/intents/I0505-energy-guard.md) already holds on every site. Both policies must additionally pay for supplying it and authenticating every sparse read.

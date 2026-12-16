# Reprice a direct attention alphabet at the Akita slot boundaries

Use Python 3.10 or later with the [signed trace planner](../packed-trace/README.md), [grid-transfer](../grid-transfer/README.md), [unit-calibration](../unit-calibration/README.md) and [window-cost](../window-cost/README.md) data. Run here

```sh
set -eu
export RAYON_NUM_THREADS=1 RUST_MIN_STACK=67108864
python3 -B price.py "$TRACEPLAN" typed
python3 -B audit.py > ../../results/unit-cost/audit.log
```

[price.py](price.py) generates the [planner catalog](../../results/unit-cost/catalog.csv) for variables 20 and checks every earlier identical shape. For Q8 and Q10 phases use rotation norm at most 257 and 1025 respectively. The Q8 proof of the bound also works with scale 1024 by triangle inequality. The corresponding net shifts after the public rotation are 7 and 9. Round each certified [head norm](../../../../research/intents/I0425-head-budget.md) up to a multiple of 2⁻¹⁶, add 6 for final rounding and take the floor of the product to bound the absolute row maximum. Use an extra sign bit above its bit length. Construct 448·N such values at candidate signed widths 8 and 16. Charge each early polynomial independently at 2²⁰ words. One late 16-bit polynomial holds 131072 field values of eight words each.

In [request.csv](../../results/unit-cost/request.csv) the bucket rows cover each late endpoint through the first one above the observed gaps. The small row uses 65536 entries and full sets B to one more than the larger of the peak gap and greatest first zero. The selected row minimizes padded producer bytes over endpoints. Use the [exact list rule](../../../../research/intents/I0427-bucket-end.md) with separate first zeros by type. The tight column is the least domain retaining the endpoint list byte price when the trace contains sufficient data. A positive-list tie requires the maximum of all unmarked gaps. For a list-free full row tight is its domain. No secret exceptions are assumed.

The public charge is 16 bytes of headers, the byte-rounded list body and either eight legacy [global test](../../../../research/intents/I0340-window-cost.md) scalars or six [unit-fold](../../../../research/intents/I0426-unit-columns.md) scalars of 16 bytes. The early and late planner commitment_B and payload_B entries add to the recipient price. first_recursive sums the planner first and recursive counts of both groups. Each reported mean spans eight single requests. The [summary](../../results/unit-cost/summary.csv) keeps only the first bucket row plus small, full and selected.

[audit.py](audit.py) checks the saved slot and public costs, the immediate predecessor of each reported positive typed tie, all endpoint decisions and summary means from archived data. See [O0157](../../../../research/observations/O0157-unit-cost.md) for the scope.

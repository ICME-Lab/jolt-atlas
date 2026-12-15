# Optimal translated residual tables and signed catalog geometry

Use Python 3.10 or newer and the [traceplan executable](../packed-trace/README.md). Align the input directory with the [archived input names and hashes](../../results/plateau-plans/sources.sha256). Only the five model files are read. The [Q10 controls](../../results/attention/quotient.csv) and [score bounds](../../results/score-bounds/bounds.csv) remain in the repository. From this directory run

```sh
python3 -B plan.py "$INPUTS" "$TRACEPLAN" > ../../results/fiber-plans/run.log
python3 -B audit.py > ../../results/fiber-plans/audit.log
```

The second command also works without the models or planner. The first enumerates intervals of constant address count in increasing order for all proper prefixes, then searches for the least feasible last width. The audit checks feasibility from the archived run lengths, then tries to improve each price by at least one bin. It works down from the largest width of each prefix block. If the remaining volume exceeds the product of unspent bins and unspent addresses, no completion can improve the price. It tries the last block at the largest eligible width within the budget. It also compares common catalog inputs against the [previous plans](../../results/plateau-plans/plans.csv).

Follow [I0325](../../../../research/intents/I0325-fiber-plans.md) for the address semantics and [O0127](../../../../research/observations/O0127-fiber-plans.md) for the results. Charge a word for each tuple of one or two mirrored addresses. For every ordinary residual bin in each slot charge enough words at the same width for any count up to the full live population. Use the offset signed representation of each word. One recipient gets a table of 16-byte entries for the actual tuple alphabet. There is no charge here for uncompressed per-cell residual storage because the residuals are computed from authenticated inputs. This still requires a reduction over those cells.

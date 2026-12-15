# Public window schedules and signed data for the direct and split tests

Use Python 3.10 or newer with the same [traceplan binary](../packed-trace/README.md). The screen reuses previous catalog rows at exactly matching signed width, number of variables and polynomial count. All other planner calls use only the dimensions of the data. No model, GPU or request regeneration is required.

```sh
export RAYON_NUM_THREADS=1 RUST_MIN_STACK=67108864
python3 -B price.py "$TRACEPLAN" > ../../results/window-cost/run.log
python3 -B audit.py > ../../results/window-cost/audit.log
```

The audit alone works on the archived results. It checks the [two archived histograms](../../results/causal-maverick/all/h100/) and the [per-head Q10 summaries](../../results/plateau-plans/heads.csv) against the list lengths. It also checks the optimum values, word dimensions and the selected planner accounts. The clipped histograms omit one known winning zero gap per row. This omission never contributes to a nonzero displacement. Use [the original CUDA indexing](../causal-maverick/attention.cu) for the special last interval, whose count is zero in both files.

[The question](../../../../research/intents/I0340-window-cost.md) gives the cost model. In choices.csv the fixed option sets B=819584 for clipped and B=512·2²⁰ for Q10. The no_list option requires no exceptions. Direct and split restrict the low width to zero and positive values respectively. All choices except data minimize padded bytes, breaking ties by raw bytes, public bytes and then B. For each B and b, by-width.csv records the best padded choice. The catalog prices a subset of these minima. It does not optimize the recipient cost. [The observation](../../../../research/observations/O0128-window-cost.md) explains the populations and omitted work.

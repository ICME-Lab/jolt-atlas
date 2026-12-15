# Short gap and count choices

[I0293](../../../../research/intents/I0293-plateau-plans.md) uses [the Q10 inputs and arithmetic](../attention/README.md) with the [signed catalog screen](../packed-trace/README.md). Use its traceplan executable, a Python environment with NumPy, a C++20 compiler and fresh scratch storage. Generate traceplan alone by running the packed-trace build script without its final line from the same directory, or use the executable from that screen. INPUTS contains p54, p216, p1024, pmax and pnext and must match [the recorded hashes](../../results/plateau-plans/sources.sha256).

```sh
PYTHON=python3 bash run.sh "$INPUTS" "$TRACEPLAN" "$SCRATCH"
python3 -B audit.py
```

The audit also works with just the archived results. It regenerates minima.csv and capped.csv. The former records the first address length attaining each separate minimum. The latter counts only source storage at 20 variables, with the public cap bytes in a separate field.

Use the mirrored body and tail with no additional padding between logical tables. The early commitment covers a signed pair code, tile words when needed and all ordinary multiplicities per slot. The mark count is fixed. The W8 and W9 Q10 cases use 128 cells per tile and two source words for the high value. The other Q10 widths use a single window. The clipped shapes have 256 cells per tile and a virtual low word only. The physical scale of the quotient, the residual windows and the count cost all vary with the source width. The small disjoint code table has 16 bytes per key for each reader.

The full comparison uses one signed byte per physical entry for W8 and two bytes otherwise. The input sizes cover the observed common gap bound for Q10 or the entire clipped interval. Multiple reads of the source and all application reductions remain outside the estimate. [O0119](../../../../research/observations/O0119-plateau-plans.md) summarizes the scope.

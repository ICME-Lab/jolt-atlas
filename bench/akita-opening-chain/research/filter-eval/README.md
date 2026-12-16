# Binary polynomial divisibility controls

Run from the repository root with Python 3.11 or later. Only the standard library and local [public data](../../results/normal/) are used.

```sh
b=bench/akita-opening-chain
python3 -B "$b/research/filter-eval/probe.py" /tmp/filter-eval "$b/results/normal"
for f in /tmp/filter-eval/*.csv
do
    cmp "$f" "$b/results/filter-eval/$(basename "$f")"
done
```

[Short lists](../../../../research/intents/I0460-row-divisibility.md), [finite counting](../../../../research/intents/I0461-filter-count.md) and [evaluation](../../../../research/intents/I0462-filter-eval.md) are separate steps. See [O0182](../../../../research/observations/O0182-filter-eval.md) for the arithmetic and archive controls. For the expected counts, materialize the matrix against the binary column filters by adding each entry into its active slots, then add each row polynomial at each active shift of its row filter. Accumulation into initial zeros counts. Do not assume that a sparse alphabet gives a faster physical layout.

The three axiom reports correspond to the identically named directories under results. Use `lake build` from research, then import Akita.RowDivisibility, Akita.FilterCount or Akita.FilterEval and use `#print axioms` on each declared theorem.

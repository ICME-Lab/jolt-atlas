# Energy of expiring write bands

Run in this directory with Python 3.12, NumPy and clang++.

```sh
python3 -B check.py
python3 -B moments.py
```

[check.py](check.py) uses arbitrary-precision integers for nearest rounding and exact rationals for the independent symmetric energy calculation. Each row in [grid.csv](../../results/band-energy/grid.csv) is one drive pattern. The [negative example](../../results/band-energy/counterexample.csv) uses the first negative length among the tested alternating drives ending with a zero.

[moments.py](moments.py) builds the existing [paired recurrence](../feedback-gram/gram.cpp) with a new clock driver in a temporary directory. It checks all 30 exhaustive small cases already in that file. Use the [old 4096-step parameters](../../results/retention-energy/heads.csv) and [reference moments](../../results/feedback-gram/heads.csv). Compare every original output before summarizing changes. For q=2^W and H=2^(17−W), lower_max uses [H,⌊H(2q−1)/(q+1)⌋] and higher_min uses [⌈2H(q+1)/(2q−1)⌉,2H]. The column safe indicates that the sufficient energy inequality holds. The renormalized count covers all visits with a carry to the next exponent, including repeated visits. Summary statistics match the [earlier experiment](../feedback-gram/README.md).

See [the question](../../../../research/intents/I0467-band-energy.md) for the conditional theorem and [the observation](../../../../research/observations/O0185-band-energy.md) for scope and limitations.

# I0498 — displacement on six exponential tables

From the repository root, with NumPy installed, run

```sh
python3 bench/akita-opening-chain/research/plateau-repair/scan.py
```

The input consists of [saved question rows](../../results/quality-confirm/items.csv), [table digests](../../results/unit-calibration/labels.csv) and [gain assignments](../../results/unit-calibration/placement.csv). No text or model is required. The script uses the same [paired percentile recurrence](../quality-confirm/compare.py) for both address treatments.

[Output](../../results/plateau-repair/) includes the calibration digest of the full 17-bit table even when a smaller alphabet is tested. Counts of forced and free addresses refer to distinct integer gaps over the tested interval. They give no estimate of how often the model visits them. See [O0210](../../../../research/observations/O0210-plateau-repair.md) and [F3376–F3381](../../../../research/Akita/PlateauRepair.lean).

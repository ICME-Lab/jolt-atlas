---
id: O0040
from: [I0113, I0171, I0172, O0035]
keywords: [Akita, grouped opening, partial point, aligned fold, schedule planner, digit width, subring]
---

# The commitment profile did not fix the shape of the opening

The original two-group and proposed five-group p54 catalogs on the pinned fp64 branch admitted the same weight and digit commitment profiles. Reusing the original aligned digit intermediates failed before a proof was produced with `InvalidInput("partial point")`. The [observed geometry](../../bench/akita-opening-chain/results/aligned-openings/initial.csv) explains the failure. The weight width stayed at 256 while the digit width rose from 128 to 256. One bit moved from the packing coordinates to the opening tail. The same change occurs on the [unrestricted prefix schedule](../../bench/akita-opening-chain/results/aligned-openings/unconstrained.csv).

Filtering the [offline candidates](../../bench/akita-opening-chain/research/causal/align.py) by the original two subring dimensions of 128 and 64 restored compatibility on both panels. The [code for admitting schedules](../../bench/akita-opening-chain/research/qwen-fold/joint.inc) still uses Akita's original parser and checks a digest of each catalog. The original registration and digit commitments remain reusable.

This condition applies to reusing the accelerated first folds. A different valid schedule could recompute its own projections. An unconstrained estimate of setup size cannot be carried over to the constrained schedule.

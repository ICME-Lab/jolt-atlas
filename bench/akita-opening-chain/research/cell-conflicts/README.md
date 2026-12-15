# Two-cell obstruction on three full Q10 cases

Use Python 3.11 or newer, NumPy, a C++20 compiler and the same public inputs as [the population test](../axis-screen/README.md). From this directory run

```sh
python3 -Bu cover.py "$PUBLIC_ROOT"
python3 -B audit.py > ../../results/cell-conflicts/audit.log
```

The [driver](cover.py) checks the relevant hashes and replays p54, p1024 and wiki23. It checks maximum gaps and all true zero counts against the original inputs. It permutes each list of zero cells by sorting the distinct row-major IDs after a fixed head-dependent bijection on unsigned 64-bit integers. This is a deterministic batching choice. No statistical argument relies on its distribution.

For each group of up to eight eligible cells the [integer routine](cover.cpp) tests every pair by [I0334](../../../../research/intents/I0334-cell-conflicts.md). Scalar uses individual coordinates. Rotary uses (i,i+64) together, eight uses four consecutive rotary pairs together, liveRotary requires both crosses causal, nested requires both crossed scores above their respective limits. Signed inputs have magnitude below 2²³, differences below 2²⁴ and 128 products of differences have sum of absolute values below 2⁵⁵. The first-fit partition adds each vertex to the first class conflicting with all of its members, creating a class if necessary. Every produced class is checked for pairwise conflicts and each partition for exact membership.

The driver independently reconstructs the first batch per head by four score substitutions per group in Python. The [offline audit](audit.py) regenerates the ceilings using only the [head table](../../results/cell-conflicts/heads.csv), the [summary](../../results/cell-conflicts/summary.csv) and earlier Q10 records. A class of size j contributes min(j,h) to the ceiling for a union of h independently fitted masks. A finer group partition gives at least as many edges for the same pairs. The first-fit covers need not be optimal or monotone.

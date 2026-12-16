# I0530 — raw exponent choices before seeing input rows

Follow [the earlier local comparison](../oblique-pair/README.md) for checkpoint, trace, stage library and environment. Retain the earlier [baseline file](../../results/oblique-pair/summary.csv) in place. From this directory run

```sh
set -e
d="$WORK/head-balance"
r=../../results/head-balance
mkdir -p "$d" "$r"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
clang++ -O3 -std=c++17 -Wall -Wextra -Werror -fPIC -dynamiclib -fsanitize=undefined -fsanitize-trap=undefined ../oblique-pair/calc.cpp -o "$d/pair.dylib"
python3 -Bu scan.py "$ROOT" "$QWEN" "$d" "$r"
```

[The script](scan.py) uses the setup and score aggregation from the earlier driver. Extend the local 24-bit cell grid to R=4295·2⁷ at v=16. The 32-bit control uses the [original head cells](../head-cells/scan.cpp) with its uniform shift chosen from the cap at the largest safe v≤22. Test the fixed 18 and 20 settings, the capped 22 setting and the weight-only registration choices. [I0530](../../../../research/intents/I0530-head-balance.md) gives the equations and limits of the proxy. The original weight norm defines balance, power and dyadic. The rounded norm defines actual and actual_power. Both power variants use the nonadjacent expansion and penalty 8. Dyadic uses the adaptive shift from the 24-bit cells with the same exponent as balance. Reproduce every numeric aggregate for control, nearest22 and dense22 at both hidden scales.

[Registration](../../results/head-balance/registration.csv) contains all candidates, including inadmissible ones. [Choices](../../results/head-balance/choices.csv) lists the exponent by head. [Heads](../../results/head-balance/heads.csv) counts scalar departures from independent nearest at the same transformed inputs when applicable. [Coordinates](../../results/head-balance/coordinates.csv), [scores](../../results/head-balance/scores.csv) and [summary](../../results/head-balance/summary.csv) cover one supplied trajectory with the original input restored at every layer. [The Lean audit](../../results/head-balance/axioms.log) covers only the conditional moments and the optimization tradeoff.

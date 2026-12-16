# I0535 — opening a digit model

Use the [pinned Akita environment](../weak-pairs/README.md) and the [folded model](../folded-prefix/README.md). WORK is an absolute scratch parent. Run from this directory with assertions enabled.

```sh
set -e
d="$WORK/level-model"
r=../../results/level-model
mkdir -p "$d" "$r"
clang++ -O3 -std=c++17 -Wall -Wextra -Werror -fPIC -dynamiclib -fsanitize=undefined -fsanitize-trap=undefined shift.cpp -o "$d/shift.dylib"
python3 -Bu weights.py "$QWEN" "$d" "$r"
bash plan.sh "$AKITA" "$d/layout"
```

[weights.py](weights.py) reads the original BF16 checkpoint, reconstructs the digits and tests signed bases of width 6 through 16. For each channel [shift.cpp](shift.cpp) searches sorted entries for a densest interval with the given number of integer codes. Equal counts retain a zero shift if possible. Charge an entire channel array of int32 offsets for a shifted tensor. Charge a uint32 position and signed int16 quotient per exception. The script checks the shifted and unshifted magnitudes. The digest in blocks.csv is of the little-endian signed finest grid.

[plan.sh](plan.sh) reuses the [signed planner](../causal/layouts.rs) and [catalog reader](../weak-division/audit.rs). The first column names the layout and source width. For square and three multiply the matrix area by four and three respectively, then round up to full polynomials at the listed height. For a two-axis square the matrix point has n−2 coordinates. A plain layout uses one value per matrix slot. For split use the indicated width only for the base, with a separate signed 3-bit group of height n+1. Its two groups are charged together. The plans allocate sites only. Combining physical blocks on extra variables requires a matching terminal. To reproduce inner digit counts sum width × 2ⁿ × digits across the profiles belonging to a catalog. See the [catalog hashes](../../results/level-model/roots.sha256), [result](../../../../research/observations/O0245-level-model.md) and [axioms](../../results/level-model/axioms.log).

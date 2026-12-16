# I0528 — odd determinant rotation

Use the [unaltered checkpoint and p1001 setup](../raw-head/README.md), [prefix-history](../prefix-history/README.md) stage.dylib and NumPy. ROOT contains the p1001 directory. WORK is the scratch parent. Run here with assertions enabled.

```sh
set -e
d="$WORK/oblique-pair"
r=../../results/oblique-pair
mkdir -p "$d" "$r"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
clang++ -O3 -std=c++17 -Wall -Wextra -Werror -fPIC -dynamiclib -fsanitize=undefined -fsanitize-trap=undefined calc.cpp -o "$d/pair.dylib"
python3 -Bu scan.py "$ROOT" "$QWEN" "$d" "$r"
```

[The driver](scan.py) reconstructs all 28 attention inputs from the original integer updates and forms new directions at h=10,8. The BF16 input gain is folded into W before rounding. The common ideal reference uses 32X/√(‖X‖²+4295/4), the original unrounded folded W, and the g26 and Q8 phase codes. At raw scale v the registered input is H, the integer W uses v−h fractional bits with per-column shifts and R=‖WH‖²+4295·2^(2v−25). Compare with a reference on the actual H and unrounded W as well as one at the selected integer W. The step called weight measures this latter difference. Local error compares a rule with the actual raw projection before the last output rounding. Components can cancel. Never add RMS errors.

The shaped control rounds v=26 to Q10 and uses the integer-root and [stride adjustment](../grid-attention/attention.py). For each raw target use the largest v no higher than the target that passes four [Gram iterations](../gram-cap/iterate.py). The [24-bit grid](../../results/oblique-pair/cells.csv) takes every prime 65536+255t in (2²³,2²⁴] with t=3 modulo 8. Use dyadic bands ending at the largest such prime and nearest midpoints within a band as in [I0476](../../../../research/intents/I0476-head-cells.md). Fixed uses the registered shift against the cap. Dynamic uses the actual nonnegative shift or zero.

[The kernel](calc.cpp) also forms M=T times the two-channel g26 rotation matrix for each true phase pair. Dense rounds every q Mᵢⱼ/√(2¹⁹R) to the nearest integer. NAF expands each signed Mᵢⱼ in nonadjacent powers and combines the corresponding individually rounded slopes. Root comparisons use integer squares and half ties away from zero. The same registered T is used on both heads. Check both scalar equations, every digit and perturbation bound. Cross counts departures from nearest at the same transformed integer input. One whole row per head receives an independent integer check of dense, NAF and direct nearest, using the centered functional for the first digit.

[Coordinates](../../results/oblique-pair/coordinates.csv), [head bounds](../../results/oblique-pair/heads.csv) and [scores](../../results/oblique-pair/scores.csv) are local to each original input. Every real causal key including the diagonal is retained. Score errors use the common g26 temperature. Total variation compares the r20 K=1 probability row with softmax on ideal g26 scores. The [summary](../../results/oblique-pair/summary.csv) contains no propagated inference or proof time. See [the arithmetic and required assumptions](../../../../research/intents/I0528-oblique-pair.md) and [the Lean audit](../../results/oblique-pair/axioms.log).

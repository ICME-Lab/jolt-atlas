# Normalization on fixed residuals

From the root, use the original inputs for the [normal scan](../normal/README.md) as `root`, and the [v16 export](../swiglu-quality/README.md) directory as `weights`. The latter contains pre, pg, pu, g, u and d. Use Python with NumPy, C++20 and an empty work directory.

```sh
b=bench/akita-opening-chain
src="$b/research/curved-cell"
clang++ -std=c++20 -O3 -fPIC -shared -Wall -Wextra -Werror "$src/crossing.cpp" -o "$work/crossing.dylib"
python3 -B "$src/scan.py" "$root" "$weights" "$work/crossing.dylib" "$work"
```

Check all 28 layer hashes and the extrema of the original X and its root for every post-attention state. Use the fixed [v16](../../../../research/observations/O0170-swiglu-quality.md) diagonal c. The last scalar is 134218, the closest integer to 2048√4295, with c=1. The budget is Σ(8h/c)²≤16384². The reference in the error computation uses the original exact epsilon. No padding contributes to the statistics.

For the search use L=2048 max c, J=max(L,4096), and lower clamp L+1 for the linear rule or L+J+1 for the quadratic. Binary search the least passing whole-row divisor up to 2²⁵. The earlier coordinates move to the next smaller divisor in order until the following change would fail. Check the pivot using the neighboring interval and the actual next square. The floating point square root only proposes an integer for the quadratic case. Check all returned thresholds with signed integers. The quadratic high stride uses margin J and the linear control uses zero margin. The latter has a separate signed code bound.

The layers file gives a row per case, layer and arithmetic. In the summary, end is exclusive. The v16 control has no pivot or high stride in this test, so its diagnostic fields for the other mechanism are placeholders. Compare centers, errors and the fraction differing from v16 on identical inputs. [O0183](../../../../research/observations/O0183-curved-cell.md) gives the scope and outcome.

# I0564 — affine repair counts

First run the [block screen](../vocabulary-blocks/README.md). Use the same signed registration, environment, cached once24 queries and request ordering. Keep a separate scratch directory.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$WORK/vocabulary-repair" ../../results/vocabulary-repair
clang++ -std=c++17 -dynamiclib -O3 -Wall -Wextra -Werror -fPIC -o "$WORK/vocabulary-repair/repair.dylib" repair.cpp
python3 -Bu screen.py "$QWEN" "$WORK/connected-claim" "$WORK/vocabulary-repair" ../../results/vocabulary-repair
```

[screen.py](screen.py) repeats the tied matrix projection at s=524288 and checks the negative counts, baseline passes and query bounds. Here floor(T/s) is twice the uniform rounded cap. [repair.cpp](repair.cpp) compares three alphabets with default a=1 and b=μ−c where μ is the row's rounded mean, c=min(μ,65535). Test a·r−b using the [same threshold at c](../../../../research/intents/I0564-vocabulary-repair.md). The observed c is at least 128.

- exact sends signed b=r−c in 25 bits. A negative b requires checking r=b+c. When b+c<0 require the original exact score.
- offset first tries a=1 and b=j·ceil(c/16) at r≥c. Use nearest j, ties up, in [0,31]. Otherwise use exact.
- affine also tries a=ceil(c/r) for 0<r<c when a≤16. Choose j at a·r by the same rule. Otherwise use exact. Both grids allow a 25-bit fallback.
- Select changes in order of decreasing saving on twice the triangular sum. Ties use increasing token ID. Leave the original when cheaper. Count one flag per block. Each change uses log₂ n position bits and a continuation bit. In a grid format charge one escape bit and either 25 bits or the five offset bits plus four slope bits in the affine arm. A list can be serialized in ID order. Do not charge row parameters, framing, exact scores or padding here.

fail counts initial failures with default b. improved and worsened compare to b=0 at the same c. bias_blocks counts blocks where default b is positive. high_alone counts sites whose standalone cost at b=0 already exceeds the threshold, including negatives. linear counts negative b. wide is the number of 25-bit offsets, wide_high its nonnegative subset. slopes counts nonunit a. largest is the maximum changes in one block and single counts blocks with one change. words counts two 16-bit slack digits per block. In row.csv minimize bits plus word_price times words separately per target, breaking ties by smaller width, then charge three selector bits per row. This is an oracle over five layouts. See [O0265](../../../../research/observations/O0265-vocabulary-repair.md).

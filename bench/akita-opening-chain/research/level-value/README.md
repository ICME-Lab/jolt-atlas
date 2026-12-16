# I0534 — shared attention threshold on p1001

Use the local [FFN setup](../level-ffn/README.md) including the prefix stage and the [head balance baseline](../../results/head-balance/scores.csv). Use this directory as the working directory. The substitutions below keep the adjusted gaps in the output of the threshold search while retaining its fine mass check.

```sh
set -e
d="$WORK/level-value"
r=../../results/level-value
mkdir -p "$d" "$r"
sed 's/out\[j\]=int32_t(tab.*/out[j]=int32_t(g[j]+t);/;s/total+=out\[j\];/total+=tab[g[j]+t]+(i==j?m-z:0);/' ../virtual-value/mass.cpp > "$d/mass.cpp"
clang++ -O3 -std=c++17 -Wall -Wextra -Werror -fPIC -dynamiclib -fsanitize=undefined -fsanitize-trap=undefined "$d/mass.cpp" -o "$d/mass.dylib"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -Bu screen.py "$TRACE" "$QWEN" "$d" "$r"
```

[screen.py](screen.py) uses the same folded input, head gains and shaped division as the [rotary comparison](../oblique-pair/README.md). Validate all 448 maximum addresses against the previous h=8 control at fine exponent 20. At each of the five finest mass resolutions recompute the smallest permitted threshold. Form every coefficient on its gaps. Check the nearest-grid inequality over the entire registered alphabet. Compute the fine shortfall explicitly and allow a signed diagonal in coarser rows. For signed rows tv reports half the L1 distance to real softmax.

Accumulate all V and O digit products feeding the chosen coefficient with sufficient integer headroom. Recheck one output per layer and arm by enumerating the two free level indices, with an independent final integer sum. In the [summary](../../results/level-value/summary.csv), weight measures RMS displacement from unquantized V and O with the same fine mass, mass measures the displacement of this last output from the reference, and worst uses the largest layer-relative error. See [O0244](../../../../research/observations/O0244-level-value.md) and [the Lean results](../../results/level-value/axioms.log).

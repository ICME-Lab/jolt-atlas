# Capped two-pole products

Use the completed [public terminal replay](../tied-terminal/README.md), its scratch build and the same Python and thread settings. Run here.

~~~sh
set -eu
u="$WORK/product-slabs"
r="$PWD/../../results/product-slabs"
mkdir -p "$u" "$r"
"$PY" -B build.py "$WORK/tied-terminal/build" "$u/build"
"$PY" -Bu study.py "$u" "$r"
~~~

The [scratch generator](build.py) chooses a cap from 21 through 26 and keeps all original words including counted zeros. Equal adjacent powers below the cap combine. The direct displacement reader uses the cumulative starting offsets. The grouped reader uses the number of coefficients already reconstructed. The local arm checks every already disclosed row against the corresponding score before removing that edge. It still tests all input IDs through the chronological claim. The stars arm retains every score in the mixed reduction. The original explicit and mixed controls have a different domain.

[Study](study.py) checks a fresh reader, seven frames, the unchanged evidence digest, decisions, graph sizes and exact reduction lengths. It appends only missing settings. Use an empty output directory within a copy of the results tree for a clean rerun. Host compilation uses optimization level one on the executable. Use the sizes, identities and operation counts here. Device timings belong to [the matched comparison](../slab-device/README.md).

The [prior results and assumptions](../../../../research/intents/I0573-product-slabs.md) identify which parts of the earlier proof apply. [ProductSlabs](../../../../research/Akita/ProductSlabs.lean) calls those theorems on each complete span. The checked [counts](../../results/product-slabs/panel.csv) cover the product only. Other application challenges and the native opening are separate.

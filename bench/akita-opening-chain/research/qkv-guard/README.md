# QKV rounding on a shared alphabet

From this directory, use the [same BF16 checkpoint](../folded-prefix/README.md) and Python 3.12 with NumPy. Reproduce the folded-prefix, level-history, deferred-updates and width-catalog measurements beforehand.

~~~sh
set -eu
d="$WORK/qkv-guard"
r=../../results/qkv-guard
mkdir -p "$d" "$r"
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 "$PY" -Bu scan.py "$QWEN" "$d" "$r" > "$r/scan.log"
~~~

[Scan](scan.py) verifies each source digest and the logical QKV and Gate arrays. It writes a scratch Q,K,V stream by layer in little-endian i32. Each logical column is the original short integer multiplied by its registered power of two. Logical and code are exact controls, with centered low digits and all high corrections. Free recomputes the least binary shift per column at the requested width. Cap limits each increase to two and retains sparse high parts. Both round directly from the folded weights with upward ties. Every restored output is an integer at the original exponent. The checked 16-bit controls coincide with both recomputations.

A position correction here uses an absolute 32-bit entry index and a signed 16-bit multiplier. The column list uses one u16 count per matrix and a 10-bit index with a 6-bit exponent per changed column. In the structural line count the first round combines adjacent input coordinates. Replace each pair of labels by an index for the entire ordered pair. Only inequivalent subtrees can have unequal evaluations on the two ends at the next round. Replicate that count once per 1024-row tile. These are possible cubic terms for channel interpolation and do not include the cost of the other sumchecks.

See [O0282](../../../../research/observations/O0282-qkv-guard.md) for the [sweep](../../results/qkv-guard/cases.csv), the distinction between physical and logical matrices and limits of this comparison.

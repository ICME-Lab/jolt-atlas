# Verifying integer row and column offsets

Use the [deferred registration](../deferred-updates/README.md), the original vocabulary arrays and their existing results. Run here with the same Python and NumPy environment.

~~~sh
set -eu
mkdir -p "$WORK/axis-offsets"
"$PY" -B screen.py "$WORK/axis-offsets" ../../results/axis-offsets
~~~

[Screen](screen.py) starts from the better single-axis width and tries decreasing powers of two. A pass propagates the constraints from changed vertices. The first pass uses both complete sides. Each rejection exports a closed walk. For successive row entries i,k in the list with associated column j, add Wᵢⱼ−Wₖⱼ, including the last to first pair. The total exceeds the admissible range width times the number of pairs. Two coordinate adjustment passes and a common shift give shorter offset lists for the accepted width. The second pass over all original blocks reads the serialized certificates and checks them independently of the optimizer.

[Observation](../../../../research/observations/O0277-axis-offsets.md) · [Formal criterion](../../../../research/Akita/AxisOffsets.lean) · [Axioms](../../results/axis-offsets/axioms.log)

# Checking mixed Gram bounds on v16

Prepare the registered binary arrays with [the v16 exporter](../swiglu-quality/README.md). Keep the [original audit](../../results/virtual-mlp/diagonal.csv) in the sibling results directory. In this directory run

```sh
set -e
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$WORK/ffn-gram" ../../results/ffn-gram
cc -std=c11 -O3 -Wall -Wextra -Werror -shared -fPIC pack.c -o "$WORK/ffn-gram/pack.so"
python3 -Bu bounds.py "$WORK/swiglu-quality/v16" ../../results/ffn-gram "$WORK/ffn-gram/pack.so"
```

[bounds.py](bounds.py) verifies the input layer digests, the signed table inequality, the original projection caps and the original worst Down coefficient. Its integer-valued binary64 GEMMs assume ordinary products and sums with correctly rounded arithmetic. Every absolute partial sum is below 2⁵³ by the checked row bounds. Use binary64 here even if a machine has faster reduced-precision BLAS. The cross Gram has entries Cᵢⱼ=uᵢ·gⱼ.

[pack.c](pack.c) uses signed 128-bit intermediates for |Kᵤ|, Kᵤ², K_g², |Kᵤ K_g| and |Kᵤ K_g+C Cᵀ|, with products taken entrywise. In this order, the five scale exponents are stored in weights.csv. For each kernel choose a common shift s by an upper bound on its largest entry. Round the nonnegative entries up after division by 2ˢ. Multiply the compressed kernel by |Down|. Split the resulting integers at bit 26 for the second contraction, then restore the scale in Python integers. The script compares selected Gram submatrices and kernel entries with independent integer formulas and checks selected contraction outputs. It keeps one digest of a comma-separated line of all per-output bounds for each method and layer.

In [bounds.csv](../../results/ffn-gram/bounds.csv), old uses the individual norms, absolute uses the first Gram, capped takes the best available first moment, uncapped combines the three identity-tail estimates and current takes both bounds for the current capped function. Mass is the largest integer multiplier under 2⁶², with bits set to −1 at zero. See [I0457](../../../../research/intents/I0457-ffn-gram.md) and [O0177](../../../../research/observations/O0177-ffn-gram.md).

# I0523 — static prefix envelopes

Use the local BF16 checkpoint and NumPy from [the model screen](../grid-quality/README.md). Use a writable scratch directory d. No inference traces or model download are needed.

```sh
set -e
r=../../results/folded-prefix
mkdir -p "$r" "$d"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B registered.py "$ROOT" "$r"
clang -O3 -fPIC -dynamiclib ../ffn-gram/pack.c -o "$d/gram.dylib"
python3 -B product.py "$ROOT" "$r" "$d/gram.dylib"
```

[Registration](registered.py) verifies SHA-256 over the whole BF16 file. For each input coordinate take the smallest shared nonnegative binary shift bringing all rounded entries of that column into [−32768,32767]. Use the [original diagonal functions](../virtual-mlp/diagonal.py). The digest covers little-endian i32 shifts followed by row-major little-endian i16 codes. Relative error is the Frobenius error divided by the norm of the unrounded gain-weight product. Check a Cauchy cap using the effective integer columns and L from [the procedure](../../../../research/intents/I0523-folded-prefix.md). Bound the replicated V in each query head before the absolute O sum. Include the final diagonal gain separately.

[Product refinement](product.py) verifies the same digests. It tests the ordinary three rounding steps and the virtual update with a label magnitude bounded only by the rounded Gate magnitude. For each output whose elementary upper bound exceeds the positive signed limit, recompute the absolute product Gram using mode 3 of [the integer packer](../ffn-gram/pack.c). Each individual Gram is a binary64 matrix product of integers. Cauchy bounds every absolute partial sum by the largest integer row square total below 2⁵³. Validate the diagonal, symmetry and selected exact entries. Form the absolute product in signed 128 bits and round it up to a power-of-two unit large enough that every nonnegative weighted row still fits 53 exact bits. Check selected coefficients with arbitrary-precision integers. Use integer arithmetic again for the last inner product, exact root and rounding charges. The last digest covers all final decimal output bounds separated by commas and one newline.

The ordinary scaled result for smaller p follows by replacing its 2²⁰ multiplier with 2^p. The capped control uses a real activation cap of 16 or 32. The uncapped bound allows the identity extension on the upper tail even if it would exceed that cap. Static registration does not check the live table, prove its authentication, or show that any particular sample approaches a sufficient bound.

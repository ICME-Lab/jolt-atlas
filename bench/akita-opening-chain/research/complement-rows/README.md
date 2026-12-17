# Common hidden rows and the 625-tile interface

Use Python 3.12 with NumPy and the [deferred updates](../deferred-updates/README.md) work directory. Keep the original BF16 checkpoint at QWEN and run from the repository root with assertions on.

~~~sh
set -eu
b=bench/akita-opening-chain
d="$WORK/complement-rows"
r="$b/results/complement-rows"
mkdir -p "$d" "$r"
clang++ -std=c++20 -Wall -Wextra -Werror -O3 -I cuda/qwen/build/akita-grouped "$b/research/complement-rows/check.cpp" -o "$d/check"
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" -Bu "$b/research/complement-rows/test.py" "$QWEN" "$d" "$r" > "$r/test.log"
~~~

[Prepare and count](test.py) joins every owner count to the original tied-star screen. Count quadratic messages as two words and cubics as three. Direct has no further dense rounds after the ten rows. Dyadic has eight tile bits and the padded target time bits. It sends one dense residual. The ledger charges every nonempty retained panel for one projected right operand. Early pair counts include padding to 256 tiles. Later model openings are outside the ledger. The checked sources provide only the small vocabulary and 224 output matrices. Recover the remaining 252 matrices directly and check their original signed logical digests. The final nine are staged in i32.

[Field check](check.cpp) uses the existing fp64.cuh extension arithmetic, a fixed mt19937_64 sequence and one row and channel point across the 625 separate model matrices. The largest (owner count, time depth) in each of six shape classes selects a test size. Supply one distinct ID per owner and synthetic query directions. Model moments have a time-separable coefficient and response, including all padded time slots. The quadratic coefficient is initially constant in groups of four rows. Use low row numbers first, force alternating zero and one on the first bad bits, and otherwise keep the generated directions. Inputs and proof messages here are test data. The short digest is a rolling checksum.

For each transmitted value the test evaluates the change of the verifier identity on adding one, with all other messages and challenges fixed. For a right operand this is its test multiplier minus the projected left coefficient. For a moment residual evaluate the full quadratic difference. For a round message test its own basis polynomial. All downstream incoming-claim multipliers are checked nonzero, including the complementary scale. This fault calculation does not replay a Fiat–Shamir proof. The aggregate and the limits of the experiment are in [O0281](../../../../research/observations/O0281-complement-rows.md).

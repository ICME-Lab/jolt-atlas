# Cubic Gate screen

From this directory use the [v16 panel](../swiglu-quality/README.md) and its NumPy environment. Keep the exact archived input, output and weight hashes. WORK is an absolute scratch directory. The code checks the inputs and recomputes the targets from the original table.

```sh
set -e
mkdir -p ../../results/cubic-read
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
clang++ -Wall -Wextra -Werror -O3 -std=c++17 -fPIC -shared moments.cpp -o "$WORK/moments.dylib"
python3 -Bu screen.py "$WORK/swiglu-quality/v16" "$WORK/moments.dylib"
```

[screen.py](screen.py) builds Gate and Up in integer units, with an absolute bound on intermediate sums before converting exact dot products back to integers. [moments.cpp](moments.cpp) uses Q16 Gate and Q20 Up in real units and the original Q10 label. For each feature set normalize the selected columns by their training norm floored at 10⁻¹², add 10⁻⁶ to the diagonal, solve and undo the scaling. The four axes use the largest training sums of squared H divided by 2^(2pre), and values H / 2^(pre+6). Fit without a centering pass. A fixed half contribution is subtracted before fitting. Ties in ranking use channel order. A separate direct prediction checks the held moments on the selected channels. The codes of the Q12 Down weights multiply each real difference. The common denominator for the relative norm is the norm of four times the rounded Q10 outputs in code units. See [O0201](../../../../research/observations/O0201-cubic-read.md) for scope and [the checked identities](../../../../research/Akita/CubicRead.lean) for the bounded arithmetic option.

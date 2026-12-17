# I0562 — authenticated head ranges

Use NumPy with the [folded model](../folded-prefix/README.md), [short-grid digests](../grid-prefix/README.md) and original Qwen3-0.6B model. No inference trace is needed.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
r=../../results/head-directory
mkdir -p "$r"
python3 -Bu bounds.py "$QWEN" "$r"
python3 -Bu directory.py "$r"
```

[bounds.py](bounds.py) uses integer row energies below 2⁵³. Every partial dot in a binary64 Gram product has integral absolute sum bounded by the maximum row energy by Cauchy. The full products have symmetry, diagonal checks and three integer sign contractions per block. The squared Gram sums, radii and integer roots use arbitrary precision. The z_frob column alone suffices for [the formal projection bound](../../../../research/Akita/HeadDirectory.lean).

[directory.py](directory.py) enumerates nonempty energy intervals. It checks the exact integer operations of the [shift code](../grid-attention/attention.py), two boundaries each side where nonnegative and representative translated encodings. The digest per band covers m,c,divisor,lower energy,exclusive upper energy,C,T as decimal integers separated by single spaces, one line per bin. m=0 denotes the direct branch. See [O0262](../../../../research/observations/O0262-head-directory.md).

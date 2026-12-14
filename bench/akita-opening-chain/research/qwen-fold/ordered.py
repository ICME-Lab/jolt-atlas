"""Evaluate an ordered query directly on all 1,024 result rows over Fp[u]/(u^2-2)."""

import sys
from pathlib import Path

import numpy as np

d = Path(sys.argv[1])
line = next(s for s in Path(sys.argv[2]).read_text().splitlines() if s.startswith("query_and_read "))
numbers = list(map(int, line.split()[1:]))
p = 2**64 - 59
assert len(numbers) == 46 and all(0 <= a < p for a in numbers)
*point, claim = zip(numbers[::2], numbers[1::2])


def mul(x, y):
    a, b = x
    c, e = y
    return (a * c + 2 * b * e) % p, (a * e + b * c) % p


def eq(point):
    vals = [(1, 0)]
    for a, b in point:
        vals = [mul(v, (1 - a, -b)) for v in vals] + [mul(v, (a, b)) for v in vals]
    return vals


ids = np.fromfile(d / "ids", "<u4")
x = np.fromfile(d / "selected.i16", "<i2").reshape(98, 1024)
w = np.fromfile(d / "weights.i16", "<i2").reshape(4096, 1024)
ordered = x[np.searchsorted(np.unique(ids), ids)]
# With signed 16-bit operands every partial sum fits within 41 bits.
prod = ordered.astype(np.float64) @ w.T.astype(np.float64)
y = (prod.astype(np.int64) + 512) // 1024
assert np.array_equal(
    y,
    np.fromfile(d.parent / "public" / "public.io", "<i4")[1024 + 98 * 1024 :].reshape(98, 4096)[
        np.searchsorted(np.unique(ids), ids)
    ],
)
left = eq(point[:10])
a, b = zip(*eq(point[10:]))
c = e = 0
assert len(left) == len(y) == 1024
for coeff, row in zip(left, y.tolist()):
    f, g = mul(coeff, (sum(map(int.__mul__, a, row)), sum(map(int.__mul__, b, row))))
    c += f
    e += g
result = c % p, e % p
assert claim == result
print("matched all", y.size, "ordered outputs and independent extension evaluation", *result)

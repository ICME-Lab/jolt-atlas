"""Check the six-column trace against its seven-column reference for the same request."""
import struct
import sys
from pathlib import Path

import numpy as np

old, new = map(Path, sys.argv[1:])
for name in ("model", "request", "hints"):
    assert (old / name).read_bytes() == (new / name).read_bytes()
p, r = struct.unpack("<II", (old / "request").read_bytes()[:8])
t = p + r - 1
d = np.fromfile(old / "digits.i8", np.int8).reshape(7, 16384, 1024)
six = np.fromfile(new / "digits.i8", np.int8).reshape(6, 16384, 1024)
low = six[:3].reshape(-1, 1024)
h = six[3:].reshape(3, 64, 256, 1024)
g = d[4:].reshape(3, 64, 256, 1024)
for j in range(3):
    assert np.array_equal(g[:, 19*j:19*j+19], h[:, 21*j:21*j+19])
assert not (g[:, 57:].any() or h[:, 63:].any())
pieces = h[:, :63].reshape(3, 3, 21, 256, 1024)
packed = pieces[:, :, 19:21].transpose(0, 2, 1, 3, 4).reshape(6, 768, 1024).astype(np.int16) + 4
assert packed.min() >= 0 and packed.max() < 4
assert (packed[:, 28*t:] == 3).all()
# Decode by Euclidean division independently of the cubic in the proof.
off = 0
for l in range(28):
    group = l // 10
    a = l % 10 * t * 54
    for c in range(12):
        n = 6 if 5 <= c <= 7 else 4
        orig = d[group, a:a+n*t].reshape(t, n, 1024)
        a += t*n
        end = off + t*(n-1)
        assert np.array_equal(orig[:, :-1], low[off:end].reshape(t, n-1, 1024))
        off = end
        u = packed[c // 2, l*t:(l+1)*t]
        assert np.array_equal(orig[:, -1], (u >> (c % 2) & 1) - 1)
    if l in (9, 19, 27):
        assert not d[group, a:].any()
m = 149 * r * 9
assert np.array_equal(d[3, :m], low[off:off+m])
assert not (d[3, m:].any() or low[off+m:].any())
print("equivalent", t, r, "rows", off+m, "high symbols", *np.bincount(packed[:, :28*t].ravel()))
# I0118 counts the pairs which can contribute before the down slope.
change = pieces[..., 0::2] != pieces[..., 1::2]
candidate = change[:, :, :3].all(axis=2) & change[:, :, 7:14].any(axis=2)
print("potential degree nine contributions", int(candidate.sum()), "of", candidate.size)

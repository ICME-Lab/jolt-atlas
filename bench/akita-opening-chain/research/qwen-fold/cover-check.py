"""Compare the covered stream to independently decoded Q10 products.

The original p1001 stream was checked against raw cached decoding.
Use that stream to check every candidate, including omitted rows.
"""

import hashlib
import math
import runpy
import struct
import sys
from pathlib import Path

import numpy as np

base = runpy.run_path(str(Path(__file__).with_name("head-cover.py")))
root, proof = map(Path, sys.argv[1:3])
original = root / "p1001"
k, v = 1024, 151936
p, r, *ids = struct.unpack("<II1025I", (original / "request").read_bytes())
ids = np.asarray(ids)
assert (proof / "request").read_bytes() == (original / "request").read_bytes()
assert (proof / "registered").read_bytes() == (original / "registered").read_bytes()
assert p == 24 and r == 1001
slab = 6 << 20


def equal(a, b, i, j, n):
    with a.open("rb") as left, b.open("rb") as right:
        left.seek(i)
        right.seek(j)
        while n:
            m = min(n, 1 << 20)
            x = left.read(m)
            assert len(x) == m and x == right.read(m)
            n -= m


orig = original / "input.bin"
new = proof / "input.bin"
length = (proof / "hints").stat().st_size
assert length == (original / "hints").stat().st_size - r * 2
assert new.stat().st_size == 246 * slab + length
equal(proof / "hints", original / "hints", 0, 0, length - r * 2)
equal(proof / "hints", new, 0, 246 * slab, length)
equal(orig, new, 0, 0, 28 * 42 * 1024 * k * 3 // 8)
equal(orig, new, 156 * slab, 132 * slab, 114 * slab)
own = np.fromfile(proof / "hints", dtype="<u2", offset=length - r * 2).astype(int)
assert (own < r).all() and np.array_equal(own[own], own)
reps = np.flatnonzero(own == np.arange(r))
assert len(reps) <= 714
c = len(reps)
x, winners = base["rows"](original, ids, p, r)
s = np.unique(ids[:-1])
known = np.zeros(v, bool)
known[s] = True
labels = ids[p:]
assert known[labels].all()
cut = 1024 * ((winners + 512) // 1024) - 513
w = base["weights"]
data = (proof / "model").read_bytes()
assert data[:398338] == (original / "model").read_bytes()
bins = np.frombuffer(data[398338:], dtype=np.uint8)
assert len(bins) == v and bins.max() < 10
norms = (3 + bins.astype(np.int64)) * 128
for start in range(0, v, 4096):
    work = w[start : start + 4096].astype(np.int64)
    assert np.all(np.sum(work**2, axis=1) <= norms[start : start + 4096] ** 2)
actual = base["dot"](x, w[s])
np.testing.assert_array_equal(winners, actual[np.arange(r), np.searchsorted(s, labels)])
assert np.all(actual <= cut[:, None] + 1024 * (s[None, :] >= labels[:, None]))
upper = np.repeat(cut[:, None], 10, axis=1)
counts = np.bincount(own, minlength=r)
for i, j in enumerate(own):
    if i == j:
        continue
    aa = int(x[j] @ x[j])
    h = (1024 * int(x[i] @ x[j]) + aa // 2) // aa
    assert 0 < h <= 2048
    dist = sum((1024 * int(a) - h * int(b)) ** 2 for a, b in zip(x[i], x[j]))
    for g in range(10):
        z = ((3 + g) * 128) ** 2 * dist
        root = math.isqrt(z)
        budget = 1024 * int(cut[i])
        ub = (budget - root - int(root * root != z)) // h
        remain = budget - h * ub
        assert remain >= 0 and remain**2 >= z
        assert remain < h or (remain - h) ** 2 < z
        upper[j, g] = min(upper[j, g], ub)
largest = 0
for (start, old), (col, gap) in zip(
    base["tiles"](original, 1024, r), base["tiles"](proof, 1024, c), strict=True
):
    assert start == col
    cols = np.arange(start, start + old.shape[1])
    scores = cut[:, None] + 1024 * (cols[None, :] >= labels[:, None]) - old
    check = known[cols]
    if check.any():
        np.testing.assert_array_equal(scores[:, check], actual[:, np.searchsorted(s, cols[check])])
    need = upper[reps][:, bins[cols]] - scores[reps]
    need[:, check] = 0
    np.testing.assert_array_equal(need, gap)
    largest = max(largest, int(gap.max()))
    assert int(gap.min()) >= 0
    assert (scores[:, ~check] <= cut[:, None]).all()
    for target in [0, c // 2, c - 1]:
        left = scores[reps[target]]
        np.testing.assert_array_equal(left, w[cols].astype(np.int64) @ x[reps[target]])
# A signed zero is the code 4 on each three-bit cell.
bias = (4 * ((1 << 24) - 1) // 7).to_bytes(3, "little")
head_start = (28 * 42 * 1024 + 148 * 9 * c) * k * 3 // 8
tail = np.fromfile(new, dtype=np.uint8, count=c * 9 * k * 3 // 8, offset=head_start).reshape(c, 9, k // 8, 3)
assert (tail[:, :, 48:, :] == np.frombuffer(bias, np.uint8)).all()
used = (28 * 42 * 1024 + 149 * 9 * c) * k * 3 // 8
pad = 132 * slab - used
assert np.fromfile(new, dtype=np.uint8, count=pad, offset=used).tobytes() == bias * (pad // 3)
print("checked original body, 114 gate slabs, model, all hints, candidate products, class radii and padding")
print(
    "representatives", c, "saved", r - c, "later", int((own > np.arange(r)).sum()), "largest", int(counts.max())
)
print("head scores", c * v, "covered original", r * v, "largest gap", largest, "padding bytes", pad)
print("assignment sha256", hashlib.sha256(own.astype("<u2").tobytes()).hexdigest())
print("packed input sha256", hashlib.file_digest(new.open("rb"), "sha256").hexdigest())

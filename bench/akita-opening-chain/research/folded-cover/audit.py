"""I0204. Compare all logits and each new 3-bit cell with the uncropped Q10 reference."""
import hashlib
import math
from pathlib import Path
import runpy
import struct
import sys

import numpy as np

root, case, dense = map(Path, sys.argv[1:4])
qf = Path(__file__).resolve().parent.parent / "qwen-fold"
base = runpy.run_path(str(qf / "head-cover.py"))
k, size, slab = 1024, 151936, 6 << 20
original = root / "p1001"
ref = dense / "pmax/public"
public = case / "public"
dump = case / "input.bin"
request = (public / "request").read_bytes()
p, r, *ids = struct.unpack("<II1025I", request)
assert (p, r) == (24, 1001) and request == (original / "request").read_bytes()
for name in ("request", "registered", "model", "joint.akita", "state-20.akita", "qa"):
    assert (public / name).read_bytes() == (ref / name).read_bytes(), name
ids = np.array(ids)
labels = ids[p:]
s, slots = np.unique(ids[:-1], return_index=True)
x, y = base["rows"](original, ids, p, r)
w = base["weights"]
bins = np.fromfile(public / "model", dtype="u1", offset=398338)
assert len(bins) == size and bins.max() < 10
assert np.all(base["norm2"] <= (128 * (bins.astype(np.int64) + 3))**2)
state = (ref / "state").read_bytes()
np.testing.assert_array_equal(np.frombuffer(state[:4*k*k], "<i4").reshape(k, k)[p-1:], x)
assert state[4*k*k:] == (public / "state").read_bytes()
old = (ref / "hints").read_bytes()
embedding = np.frombuffer(old[:2*k*k], "<i2").reshape(k, k)
np.testing.assert_array_equal(embedding[slots], w[s])
owner = np.frombuffer(old[2*k*k:], "<u2").astype(int)
assert len(owner) == r and np.array_equal(owner[owner], owner)
extra = np.flatnonzero(owner != np.arange(r))
reps = np.flatnonzero(owner == np.arange(r))
needed = np.union1d(extra, owner[extra])
c = len(reps)
assert 1 <= c <= 712 and len(s) <= k
known = np.zeros(size, bool)
known[s] = True
assert known[labels].all()
cross = (x[extra] * x[owner[extra]]).sum(axis=1)
energy = (x[needed]**2).sum(axis=1)
expected = (owner.astype("<u2").tobytes() + y.astype("<i4").tobytes()
            + energy.astype("<i8").tobytes() + cross.astype("<i8").tobytes())
assert expected == (public / "hints").read_bytes()
with dump.open("rb") as f:
    f.seek(246*slab)
    trace = f.read()
assert trace.endswith(expected)
with (original / "hints").open("rb") as f:
    assert f.read(len(trace)-len(expected)) == trace[:-len(expected)]
    assert f.read() == y.astype("<i4").tobytes()
del trace
cut = 1024 * ((y + 512) // 1024) - 513
upper = np.repeat(cut[:, None], 10, axis=1)
for i in extra:
    j = owner[i]
    aa = int(x[j] @ x[j])
    h = (1024 * int(x[i] @ x[j]) + aa // 2) // aa
    assert 0 < h <= 2048
    dist = sum((1024 * int(a) - h * int(b))**2 for a, b in zip(x[i], x[j]))
    for g in range(10):
        z = ((3+g)*128)**2 * dist
        root_ = math.isqrt(z)
        upper[j, g] = min(upper[j, g], (1024 * int(cut[i])-root_-(root_*root_ != z)) // h)
body = 28*42*k
with (original/"input.bin").open("rb") as a, dump.open("rb") as b:
    for start, dest, length in [(0, 0, body*k*3//8), (156*slab, 132*slab, 114*slab)]:
        a.seek(start)
        b.seek(dest)
        while length:
            n = min(length, 1 << 20)
            assert a.read(n) == b.read(n)
            length -= n

# Reconstruct each tile independently, including its padding. No top-k filter.
bias = 4*((1 << 27)-1)//7
def cells(v):
    assert v.shape[1] == k and int(v.min()) >= 0 and int(v.max()) < 1 << 27
    planes = (v.astype(np.uint32)[:, None, :] >> np.arange(0,27,3,np.uint32)[None,:,None]) & 7
    words = np.bitwise_or.reduce(planes.reshape(-1, 8) << np.arange(0,24,3,np.uint32), axis=1)
    return words.astype("<u4").view("u1").reshape(-1,4)[:,:3].tobytes()

winners = np.full(r, -1)
best = np.full(r, -2**62, dtype=np.int64)
with dump.open("rb") as f:
    f.seek(body*k*3//8)
    for start, old_gap in base["tiles"](original, k, r):
        ix = np.arange(start, start+old_gap.shape[1])
        scores = base["dot"](x, w[ix])
        np.testing.assert_array_equal(cut[:,None]+1024*(ix[None,:]>=labels[:,None])-scores, old_gap)
        assert np.all(scores[:,~known[ix]] <= cut[:,None])
        rounded = (scores+512)//1024
        j = np.argmax(rounded, axis=1)
        v = rounded[np.arange(r), j]
        better = v > best
        winners[better] = start+j[better]
        best = np.maximum(best, v)
        buf = np.full((c,k), bias, dtype=np.int64)
        buf[:,:len(ix)] = np.where(known[ix][None,:], old_gap[reps], upper[reps][:,bins[ix]]-scores[reps])
        packed = cells(buf)
        assert f.read(len(packed)) == packed, start
    np.testing.assert_array_equal(winners, labels)
    small = np.full((len(extra),k), bias, dtype=np.int64)
    small[:,:len(s)] = cut[extra,None]+1024*(s[None,:]>=labels[extra,None])-base["dot"](x[extra],embedding[slots])
    packed = cells(small)
    assert f.read(len(packed)) == packed
    padding = 132*slab-f.tell()
    assert padding == (132*16384-body-9*(149*c+r-c))*k*3//8
    assert f.read(padding) == cells(np.full((1,k),bias))*(padding//(9*k*3//8)) + cells(np.full((1,k),bias))[:padding%(9*k*3//8)]
print("positions", r, "labels", len(s), "roots", c, "other", len(extra), "norms", len(needed), "cross", len(cross))
print("full Q10 logits", r*size, "checked dense", c*size, "short", (r-c)*len(s), "body planes", body, "gate tables", 114)
print("all winners and rounded ties agree, all norm buckets, gaps, Gram entries, body, gate digits and padding match")
print("hints bytes",len(expected),"padding bytes",padding,"max norm",energy.max(),"max abs cross",abs(cross).max())
print("packed SHA256",hashlib.file_digest(dump.open("rb"),"sha256").hexdigest())

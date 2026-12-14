"""Independent QWEN3S13 check. Input from bench/qwen3_segment_input.py."""

import hashlib
import math
import sys
from pathlib import Path

import numpy as np

path, tokens, d = map(Path, sys.argv[1:])
d.mkdir(exist_ok=True)
ids = np.fromstring(tokens.read_text(), dtype=np.int64, sep=" ")
keys, first, slot = np.unique(ids, return_index=True, return_inverse=True)
slot = slot.ravel()
assert len(ids) == 1024 and 0 <= ids.min() and ids.max() < 151936
slots = len(keys)
with path.open("rb") as f:
    assert f.read(8) == b"QWEN3S13"
    meta = np.fromfile(f, "<i8", 13)
    print("export", *meta)
    assert tuple(meta[:7]) == (1024, 1024, 16, 8, 128, 3072, 24)
    assert meta[8] == 4295 and meta[9] == 20 and meta[12] == 30

    def get(*shape):
        return np.fromfile(f, "<i8", math.prod(shape)).reshape(shape)

    co, si, exp, silu = get(1024, 64), get(1024, 64), get(4096), get(513)
    emb = get(1024, 1024)
    mats = [
        get(o, i)
        for o, i in [
            (2048, 1024),
            (1024, 1024),
            (1024, 1024),
            (1024, 2048),
            (3072, 1024),
            (3072, 1024),
            (1024, 3072),
        ]
    ]
    gi, gq, gk, go = get(1024), get(128), get(128), get(1024)
    assert not f.read(1)
assert np.array_equal(emb[first][slot], emb)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def write(name, b):
    (d / name).write_bytes(b)
    print(name, len(b), sha(b))


def pack(a, t):
    v = a.astype("<" + t)
    assert np.array_equal(a, v)
    return v.tobytes()


def norm(x, gain):
    rad = (x * x).sum(axis=-1) * (4096 // x.shape[-1]) + 4295
    root = np.array([math.isqrt(int(z)) for z in rad.ravel()], np.int64).reshape(rad.shape)
    mult = ((128 * 1024 << 14) + root) // (2 * root)
    return (x * mult[..., None] * gain + 2**23) >> 24


def gemm(a, b):
    assert int(abs(a).max()) * int(abs(b).max()) * a.shape[-1] < 2**52
    return (a.astype(np.float64) @ b.astype(np.float64)).astype(np.int64)


def rotate(x):
    a, b = np.split(x, 2, axis=-1)
    c, s = co[:, None], si[:, None]
    return (np.concatenate([a * c - b * s, b * c + a * s], axis=-1) + 8) >> 4


def rounded(x, shift):
    return (x + 2 ** (shift - 1)) >> shift


def measure(label, a):
    print(label, a.shape, int(a.min()), int(a.max()), sha(pack(a, "i8")))


x = norm(emb[first], gi)
raw = [rounded(gemm(x, w.T), 10) for w in mats[:3]]
q, k, v = (u.reshape(slots, -1, 128) for u in raw)
qr = rotate(norm(q, gq)[slot])
kr = rotate(norm(k, gk)[slot])
# Check the whole triangle, including the final position, before selecting one row.
att = np.empty((1024, 16, 128), np.int64)
nums = []
dens = []
ix = np.arange(1024)
mask = ix[:, None] >= ix
order = np.argsort(slot, kind="stable")
start = np.r_[0, np.cumsum(np.bincount(slot))[:-1]]
active = total = last_active = last_total = 0
for h in range(16):
    j = h // 2
    scores = gemm(qr[:, h, :], kr[:, j, :].T)
    peak = np.where(mask, scores, -(2**62)).max(axis=1, keepdims=True)
    bins = (peak - scores) >> int(meta[9])
    a = np.where(mask, exp[bins.clip(0, len(exp) - 1)], 0)
    mass = np.add.reduceat(a[:, order], start, axis=1)
    active += np.count_nonzero(mass)
    total += np.count_nonzero(a)
    last_active += np.count_nonzero(mass[-1])
    last_total += np.count_nonzero(a[-1])
    den = a.sum(axis=1, keepdims=True)
    assert np.array_equal(den, mass.sum(axis=1, keepdims=True)) and den.min() > 0
    num = gemm(a, v[slot, j, :])
    assert np.array_equal(num, gemm(mass, v[:, j, :]))
    att[:, h] = (2 * num + den) // (2 * den)
    nums.append(num[-1])
    dens.append(den[-1, 0])
print("nonzero causal positions", total, "nonzero buckets", active)
print("last nonzero", last_total, last_active, "prefix buckets", 16 * int((1024 - first).sum()))
print(
    "causal MAC",
    16 * 1024 * 1025 // 2 * 128,
    "bucket MAC",
    16 * 1024 * slots * 128,
    "nonzero MAC",
    total * 128,
    active * 128,
)
measure("attention", att)
print("denominators", *dens)
av = np.array(nums)
o = gemm(mats[3], att[-1].ravel())
res = emb[-1] + rounded(o, 10)
post = norm(res, go)
gate = gemm(mats[4], post)
up = gemm(mats[5], post)
g = rounded(gate, 16)
act = silu[g.clip(-256, 256) + 256] + np.maximum(0, g - 256)
gated = rounded(act * rounded(up, 10), 4)
down = gemm(mats[6], gated)
output = res + rounded(down, 10)
for label, a in [
    ("q", q[slot[-1]]),
    ("k", k),
    ("av", av),
    ("o", o),
    ("gate", gate),
    ("up", up),
    ("gated", gated),
    ("down", down),
    ("output", output),
]:
    measure(label, a)
tiles = [
    w[r : r + 1024, c : c + 1024]
    for w in mats
    for r in range(0, w.shape[0], 1024)
    for c in range(0, w.shape[1], 1024)
]
assert len(tiles) == 15
tiles = np.stack(tiles + [np.zeros_like(tiles[0])])
assert abs(tiles).max() < 2048 and (tiles[:4] ** 2).sum(axis=-1).max() < 2**24
write("weights.i16", pack(tiles, "i2"))
write("ids", pack(ids, "u4"))
write("embeddings.i16", pack(emb[first], "i2"))
write(
    "constants",
    b"".join(pack(a, "i4") for a in [gi, gq, gk, go])
    + pack(co, "i1")
    + pack(si, "i1")
    + pack(exp, "u1")
    + pack(silu, "i2"),
)
write(
    "hints",
    pack(q[slot[-1]], "i2") + pack(k, "i2") + b"".join(pack(a, "i4") for a in [av, o, gate, up, down]),
)
write("output.i32", pack(output, "i4"))
if slots == 98:
    # Generate the public and ordered-query controls from the same export.
    for variant in ("public", "packed"):
        work = d / variant
        work.mkdir(exist_ok=True)
        (work / "weights.i16").write_bytes(pack(tiles[:4], "i2"))
        if variant == "public":
            (work / "public.io").write_bytes(
                pack(ids, "u4") + pack(x, "i4") + pack(np.hstack(raw), "i4")
            )
        else:
            (work / "ids").write_bytes(pack(ids, "u4"))
            (work / "selected.i16").write_bytes(pack(x, "i2"))

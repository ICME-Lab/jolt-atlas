"""Integer transfer census on the long fixture. Selection sees all logits.
No score from this script is trusted by the verifier.
"""

import csv
import math
import runpy
import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np

original = runpy.run_path(str(Path(__file__).with_name("head-cover.py")))
k, v = original["k"], original["v"]
w = original["weights"]
path = Path(sys.argv[1]) / "p1001"
raw = (path / "request").read_bytes()
p, r = struct.unpack("<II", raw[:8])
ids = np.frombuffer(raw, dtype="<u4", offset=8).astype(np.int64)
x, win = original["rows"](path, ids, p, r)
labels = ids[p:]
known = np.zeros(v, bool)
known[ids[:-1]] = True
assert known[labels].all()
limit = (1024 * ((win + 512) // 1024) + 511 - 1024).tolist()
gain = abs(np.fromfile(path / "model", dtype="<i4", count=k, offset=28 * 9216)).astype(np.int64)
energy = sum(np.einsum("ij,ij->j", part, part, dtype=np.int64) for part in np.array_split(w, 64))
joint = np.maximum(1, gain) / np.sqrt(energy)
norm_x = np.sqrt(np.mean(x.astype(float) ** 2, axis=0))
variants = [
    ("uniform", np.ones(k)),
    ("gain", np.maximum(1, gain)),
    ("gain-weight", joint),
    ("weight", 1 / np.sqrt(energy)),
    ("request-oracle", np.maximum(1, norm_x) / np.sqrt(energy)),
]
tests = []
for name, z in variants:
    # Powers of two chosen from the scale heuristic. Only exact integer
    # radii and assignments, not these estimates, enter the inequality.
    shift = np.clip(np.rint(np.log2(z / np.median(z)) / 2), -2, 2).astype(np.int64)
    c = 1 << (2 + shift)
    d = 1 << (2 - shift)
    assert (c * d == 16).all()
    squared = np.concatenate([np.sum((part * c) ** 2, axis=1) for part in np.array_split(w, 64)])
    radii = np.array([(math.isqrt(int(q) - 1) + 1 if q else 0) for q in squared])
    assert ((radii * radii >= squared) & ((radii - 1) ** 2 < squared)).all()
    print(
        name, "weights", dict(Counter(shift.tolist())), radii.min(), np.median(radii), radii.max(), flush=True
    )
    g = original["dot"](x * d, x * d)
    for step in [128, 32]:
        radius, bucket = np.unique((radii + step * 4 - 1) // (step * 4) * step * 4, return_inverse=True)
        maxima = np.full((r, len(radius)), -(2**60), np.int64)
        tests.append((name, step, g, radius, bucket, maxima))
for start, gap in original["tiles"](path, 1024, r):
    cols = np.arange(start, start + gap.shape[1])
    scores = np.asarray(limit)[:, None] + 1024 - 1024 * (cols[None, :] < labels[:, None]) - gap
    off = ~known[cols]
    for _, _, _, _, b, u in tests:
        local = b[cols]
        for a in np.unique(local[off]):
            np.maximum(u[:, a], scores[:, off & (local == a)].max(axis=1), out=u[:, a])


def cover(edges, greedy):
    # Each active representative is a member of its own disjoint group.
    anchors = []
    rep = [-1] * r
    free = set(range(r))
    while free:
        i = min(free) if not greedy else max(free, key=lambda a: (len(edges[a] & free), -a))
        anchors.append(i)
        group = edges[i] & free
        assert i in group
        for j in group:
            rep[j] = i
        free.difference_update(group)
    assert all(rep[i] in anchors and rep[rep[i]] == rep[i] and i in edges[rep[i]] for i in range(r))
    return rep, anchors


def solve(name, step, g, radius, b, u, out):
    live = u[0] != -(2**60)
    upper = u[:, live].tolist()
    radii = [int(z) ** 2 for z in radius[live]]
    g = g.tolist()
    edges = [set() for _ in range(r)]
    for a in range(r):
        aa = g[a][a]
        bound = upper[a]
        assert max(bound) <= limit[a]
        for i in range(r):
            cross = g[a][i]
            h = max(0, (1024 * cross + aa // 2) // aa)
            dist = 1024**2 * g[i][i] + h * h * aa - 2048 * h * cross
            assert dist >= 0
            for rad, mx in zip(radii, bound):
                room = 16 * (1024 * limit[i] - h * mx)
                if room < 0 or room * room < rad * dist:
                    break
            else:
                edges[a].add(i)
    for greedy in [False, True]:
        assignments, anchors = cover(edges, greedy)
        saved = r - len(anchors)
        planes = (28 * 42 * 1024 + 149 * 9 * len(anchors) + 16383) // 16384
        row = [
            name,
            step,
            len(radii),
            int(greedy),
            sum(map(len, edges)) - r,
            len(anchors),
            saved,
            planes,
            max(Counter(assignments).values()),
            sum(j > i for i, j in enumerate(assignments)),
            saved * v * k,
            len(anchors) * len(radii) * 4,
        ]
        print(*row, flush=True)
        out.writerow(row)


with Path(sys.argv[2]).open("w") as f:
    out = csv.writer(f, lineterminator="\n")
    out.writerow(
        "metric step classes greedy transfers representatives saved D largest_group forward saved_head_mac upper_bytes".split()
    )
    for test in tests:
        solve(*test, out)
        f.flush()

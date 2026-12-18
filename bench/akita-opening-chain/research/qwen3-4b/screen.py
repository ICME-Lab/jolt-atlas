"""Exact tied readout, 4B head registration. Use the Q40 replay inputs in qwen4b."""
import csv
import hashlib
import math
import sys
from pathlib import Path

import numpy as np

model = "Qwen3-4B-Instruct-2507"
work = Path(sys.argv[1])
results = Path(__file__).resolve().parents[2] / "results"
out = results / "qwen3-4b"
out.mkdir(exist_ok=True)
T, K, V = 1023, 2560, 151936
B, U, grid, wide = 65536, 1 << 22, 8192, 1 << 20
if not __debug__:
    raise RuntimeError("enable checks")


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def load(file):
    with (results / file).open() as f:
        return list(csv.DictReader(f))


def ceil_sqrt(a):
    return np.array([math.isqrt(int(x) - 1) + 1 if x else 0 for x in a], dtype=np.int64)


def norm(a):
    return ceil_sqrt(np.einsum("ij,ij->i", a, a))


def bits(w, n):
    return np.floor(np.ldexp(w, n) + 0.5).astype(np.int64)


gain = bits(np.load(work / "ffn" / (model + "-tied.npz"))["gain"], 10).reshape(K)
A = int(abs(gain).max()) * (math.isqrt(2686977279) + 1)
norms = np.zeros(V, np.int64)
weights = np.empty((V, K))
start = 0
for row in load("qwen35-transfer/cover-ranges.csv"):
    if row["model"] != model:
        continue
    i, j = int(row["first"]), int(row["first"]) + int(row["rows"])
    assert start == i
    path = work / "ffn/embedding" / f"{model}-{row['offset']}-{row['stop']}.bf16"
    raw = np.memmap(path, dtype="<u2", mode="r", shape=(j - i, K))
    assert sha(raw) == row["sha256"]
    w = bits((raw.astype("<u4") << 16).view("<f4").astype(float), 12)
    assert abs(w).max() < 32768
    weights[i:j] = w
    norms[i:j] = norm(w)
    start = j
assert start == V and A * norms.max() < 2**53
expected = {r["history"]: r for r in load("qwen4b/headquality4.csv") if r["arm"] == "head"}
rows = []
print("registration", A, norms.min(), norms.max(), sha(norms), flush=True)
for ref in load("qwen4b/headaddresses4.csv"):
    key = ref["history"]
    data = np.load(work / "single-ffn" / f"headend4-{key}.npz")
    assert sha(data["head"]) == ref["h_sha256"]
    y = data["head"][:T] * gain
    ny = norm(y)
    assert ny.max() <= A
    S = y.astype(float) @ weights.T
    assert np.max(np.abs(S[::111])) <= A * norms.max()
    assert np.array_equal(S[::111, ::4093], y[::111] @ weights[::4093].astype(np.int64).T)
    lo, hi = S.min(axis=1).astype(np.int64), S.max(axis=1).astype(np.int64)
    top = np.empty((T, 20), np.int64)
    best = np.empty(T, dtype="<i4")
    for i, raw in enumerate(S):
        z = (raw.astype(np.int64) + U // 2) // U
        best[i] = z.argmax()
        top[i] = np.partition(z, V-20)[-20:]
    assert sha(best) == expected[key]["winner_sha256"]
    cut = [z * U - U // 2 - 1 for z in (top.max(axis=1), top.min(axis=1))]
    s = grid * np.maximum.reduce([np.ones_like(ny), (cut[0] - lo) // (grid * wide) + 1,
                                (ny + (32767-26)*grid-1) // ((32767-26)*grid)])
    q = (y + s[:, None] // 2) // s[:, None]
    nq = norm(q)
    err = norm(y - q*s[:, None])
    e = (err + s - 1) // s
    assert np.all((nq <= 32767) & (s*nq < 2**32-A) & (e <= 26))
    c = q.astype(float) @ weights.T
    assert np.array_equal(c[::111, ::4093], q[::111] @ weights[::4093].astype(np.int64).T)
    for which, boundary in zip([1, 20], cut):
        count = []
        low, high = [], []
        h = hashlib.sha256()
        for i in range(T):
            D = boundary[i] // s[i] - e[i]*norms - c[i].astype(np.int64)
            assert D.min() >= (boundary[i] - hi[i]) // s[i] - 2*e[i]*norms.max()-1
            assert D.max() <= (boundary[i] - lo[i]) // s[i]
            assert -wide <= D.min() and D.max() < wide
            hit = np.flatnonzero(D < 0)
            assert len(hit) >= which and np.all(S[i, D >= 0] <= boundary[i])
            h.update(hit.astype("<i4"))
            h.update(S[i, hit].astype("<i8"))
            count.append(len(hit))
            low.append(D.min())
            high.append(D.max())
        row = dict(history=key, kept=which, rows=T, radius=norms.max(), max_y=A,
                   min_j=s.min()//grid, max_j=s.max()//grid, max_e=e.max(), max_q=nq.max(),
                   lower=min(low), upper=max(high), total=sum(count), most=max(count),
                   p99=int(np.quantile(count,.99,method="higher")), outside=sum(count)-T*which,
                   min_raw=lo.min(), max_raw=hi.max(), winner_sha256=sha(best),
                   query_sha256=sha(q), positions_and_scores_sha256=h.hexdigest())
        rows.append(row)
        print(*list(row.values())[:17], flush=True)
    del c, S
with (out / "screen.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

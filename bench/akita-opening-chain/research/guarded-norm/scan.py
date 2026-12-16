"""I0470. Replay Q10 states with two exact encodings and one changed reciprocal."""
import csv
import math
import struct
import sys
from pathlib import Path

import numpy as np

base = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(base / "research/attention"))
from measure import tensor

B, D, M = 1 << 16, 1 << 24, 239
Q, J = M * D - 3, (B - 1) * (B - 5) + B
P = 2**64 - 59
out = base / "results/guarded-norm"
out.mkdir(exist_ok=True)
ref = list(csv.DictReader((base / "results/normal/residual.csv").open()))
index = {(r["case"], int(r["step"])): r for r in ref}
assert len(index) == 513
assert all(q % 8 == 5 and all(q % t for t in range(2, math.isqrt(q) + 1)) for q in [Q, J])
assert 102 * 2**57 + (1 << 32) * 134479359 < P


def save(name, rows):
    with (out / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def count(a):
    return int(np.count_nonzero(a))


def peak(a):
    return int(abs(a).max())


def high(a):
    return (a + B // 2) >> 16


def words(x, stride):
    h = np.minimum(B - 1, x // stride)
    l = x - h * stride
    assert h.min() >= 0 and 0 <= l.min() and l.max() < B
    return h, l


def test(x, g, name, i):
    xh = high(x)
    s = (x * x).sum(axis=1)
    h = np.fromiter((math.isqrt(w) for w in 4*s + 4295), np.int64)[:, None]
    sigma = ((1 << 31) + h) // (2*h)
    assert peak(x) <= 2**23 and peak(xh) <= 127 and peak(g) <= 196608
    assert peak(x * sigma) <= (1 << 29) + (1 << 22) and s.max() <= 1 << 56
    n = x * sigma * g + D // 2
    y = n >> 24
    yh = high(y)
    r = n & (D - 1)
    assert peak(yh) <= 127 and peak(n) < 2**47
    row = dict(case=name, step=i, sites=x.size, Xmax=peak(x), Xhigh=count(xh),
               Gmax=peak(g), Ymax=peak(y), Yhigh=count(yh), ties=count(r == 0))
    if name != "p1001":
        assert all(int(index[name, i][k]) == row[k] for k in
                   ["Xmax", "Xhigh", "Gmax", "Ymax", "Yhigh", "ties"])
    # Exact dyadic split, with a costly label on the high word.
    w = n >> 32
    a = (n >> 16) & (B - 1)
    l = n - (w << 32) - (a << 16)
    assert -32768 <= w.min() and w.max() < 32768 and l.min() >= 0 and l.max() < B
    assert np.array_equal((w << 8) + (a >> 8), y)
    assert np.array_equal(((a & 255) << 16) + l, r)
    row.update(Wmax=peak(w))
    # Guarded prime with two ordinary range reads after the input check.
    cap = 33 * abs(g) + 2
    c = (M * D - 6 * cap - B) // (B - 1)
    span = c * (B - 1) + B
    assert np.all((0 < c) & (c <= B) & (span + 6 * cap <= M * D))
    address = M * n - Q * y - 3 * cap
    edge = (address < 0) | (address >= span)
    h0, lo = words(np.where(edge, 0, address), c)
    pub = r[edge] >> 16
    assert np.all((0 <= pub) & (pub <= 255))
    used = y - B*yh
    lo[edge] = r[edge] & (B - 1)
    a0 = np.where(edge, used + B // 2, h0)
    assert a0.min() >= 0 and a0.max() < B
    # Decode without reading y again. At exceptions recover the integer first.
    adj = M*n - Q*B*yh - 3*cap - c*a0 - lo
    adj[edge] = Q * (a0[edge] - B // 2)
    assert peak(adj) < 2**57 and np.all(adj % Q == 0)
    y0 = adj // Q + B*yh
    assert np.all(abs(y0) <= cap) and np.array_equal(y0, y)
    assert np.array_equal(n[edge] - D*y0[edge], B*pub + lo[edge])
    assert np.all((0 <= n - D*y0) & (n - D*y0 < D))
    row.update(edges=count(edge), lower=count(address < 0), ties_guard=count((r == 0) & edge),
               outer=count((pub == 0) | (pub == 255)), max_a=peak(adj),
               high_edge=count(yh[edge]), min_stride=int(c.min()), max_stride=int(c.max()))
    # Stride prime, one scalar reciprocal per row. Same h and gain.
    qs = (128 * J + h) // (2*h)
    nn = x * qs * g + J // 2
    yy = nn // J
    hh = high(yy)
    assert peak(hh) <= 127 and peak(nn) < 2**55
    b, l = words(nn - J*yy, B-5)
    v = nn - J*B*hh - (B-5)*b - l
    assert peak(v) < 2**57 and np.all(v % J == 0) and np.array_equal(v//J+B*hh, yy)
    target = (64. * x * g) / np.sqrt(4.*s[:, None] + 4295.)
    row.update(stride_high=count(hh), changed=count(yy != y), change_max=peak(yy-y),
               sse=float(np.square(y-target).sum()), sse_stride=float(np.square(yy-target).sum()),
               peak=float(abs(y-target).max()), peak_stride=float(abs(yy-target).max()))
    return row


def run(root, name):
    here = root / name if name.startswith("p") else root / "pnext" / name
    model = here / "model" if name.startswith("p") else here.parent / "model"
    p, r = struct.unpack_from("<II", (here / "request").read_bytes())
    t = p + r - 1
    gain = np.fromfile(model, "<i4", 28 * 2304 + 1024).astype(np.int64)
    data = np.memmap(here / "hints", mode="r", dtype="<i2")
    x = data[:t*1024].astype(np.int64).reshape(t, 1024)
    data = data[t*1024:]
    rows = []
    for i in range(57):
        start = (i // 2) * 2304 + (i % 2) * 1280
        rows.append(test(x, gain[start:start + 1024], name, i))
        if i < 56:
            for _ in range(5 if i % 2 == 0 else 1):
                w, data, _ = tensor(data, t * 1024)
            x += w
    assert len(data) == r * (1 if name == "pmax" else 2)
    return rows


def summary(name, rows):
    def total(k):
        return sum(r[k] for r in rows)
    def largest(k):
        return max(r[k] for r in rows)
    n, ne = total("sites"), total("edges")
    return dict(case=name, sites=n, old_reads=4*n, guarded_reads=3*n, dyadic_unary=2*n,
                dyadic_label=n, Yhigh=total("Yhigh"), Wmax=largest("Wmax"), edges=ne,
                lower=total("lower"), ties=total("ties_guard"), outer=total("outer"),
                high_edge=total("high_edge"), edge_ppm=1e6*ne/n, packed_edge_bytes=4*ne,
                stride_Yhigh=total("stride_high"), stride_changes=total("changed"),
                change_max=largest("change_max"), rms=math.sqrt(total("sse")/n),
                rms_stride=math.sqrt(total("sse_stride")/n), peak=largest("peak"),
                peak_stride=largest("peak_stride"))


all_rows, stats = [], []
for name in [*dict.fromkeys(r["case"] for r in ref), "p1001"]:
    rows = run(Path(sys.argv[1]), name)
    if name != "p1001":
        all_rows += rows
    stats.append(summary(name, rows))
    print(name, stats[-1], flush=True)
stats.append(summary("old-nine", all_rows))
save("steps", all_rows + rows)
save("summary", stats)
print(stats[-1])

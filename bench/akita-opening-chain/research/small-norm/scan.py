"""I0471. Compare arithmetic on identical states, using integral multipliers."""
import csv
import math
import struct
import sys
from pathlib import Path
import numpy as np

base = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(base / "research/attention"))
from measure import tensor

root = Path(sys.argv[1])
out = base / "results/small-norm"
out.mkdir(exist_ok=True)
old = list(csv.DictReader((base / "results/guarded-norm/steps.csv").open()))
index = {(r["case"], int(r["step"])): r for r in old}
assert len(index) == 570
B, D, J, Q, K = 65536, 1 << 24, 4294639621, 65437, 1 << 28
assert Q % 8 == 5 and all(Q % i for i in range(2, math.isqrt(Q)+1))


def save(name, rows):
    with (out / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def nearest(z, d):
    k = ((math.isqrt((2*z)**2 // d) + 1) // 2)
    return -k if z < 0 else k


def scale(r, w):
    return np.fromiter((nearest(64*w, int(d)) for d in r), np.int64)[:, None]


def peak(a):
    return int(abs(a).max())


def parts(g, kind):
    if kind == "one":
        return [(1, g)]
    if kind == "odd":
        b = abs(g) & -abs(g)
        return [(int(m), np.where(b == m, g // m, 0)) for m in np.unique(b) if m]
    radix = 2 if kind == "naf" else 64
    data, t, z = [], 1, g.copy()
    while z.any():
        digit = (np.where((z & 1) == 0, 0, 2 - (z & 3)) if kind == "naf"
                 else (z + 32) % 64 - 32)
        if digit.any():
            data.append((t, digit))
        z = (z-digit) // radix
        t *= radix
    assert np.array_equal(sum(t*v for t, v in data), g)
    return data


def test(name, i, x, g):
    n = len(x)
    r = 4*(x*x).sum(axis=1) + 4295
    h = np.fromiter(map(math.isqrt, r), np.int64)[:, None]
    y = (x * (((1 << 31) + h) // (2*h)) * g + D // 2) // D
    hi = (x + B // 2) >> 16
    lo = x - B*hi
    rr, cc = np.nonzero(hi)
    orig = index[name, i]
    assert (int(orig["sites"]), int(orig["Xhigh"]), int(orig["Ymax"])) == (x.size, len(rr), peak(y))
    assert peak(lo) <= B//2 and peak(hi) <= 127 and peak(g) <= 196608
    target = (64.*x*g)/np.sqrt(r[:, None].astype(float))
    bias = np.fromiter((nearest(64*Q*B*int(w)*int(v), int(d))
                        for w, v, d in zip(hi[rr, cc], g[cc], r[rr])), np.int64)
    sr = scale(r, Q*K)
    assert int(sr.max()) * peak(g) + K//2 < 1 << 63
    a = (sr*g + K//2) // K
    ng = len(np.unique(g))
    info = dict(case=name, step=i, sites=x.size, distinct_g=ng, dense_pairs=n*ng, high=len(rr),
                max_gain=peak(g))
    rows = []

    def emit(mode, q, product, terms, nnz, adjust=False, delta=0):
        if adjust:
            product[rr, cc] += bias
        raw = product + q // 2
        yy = raw // q
        z = (yy + B // 2) >> 16
        low = yy - z * B
        rem = raw - q*yy
        assert rem.min() >= 0 and rem.max() < q
        if q == J:
            u = np.minimum(rem // (B-5), B-1)
            assert (rem - u*(B-5)).max() < B
        assert np.array_equal(raw - q*B*z - rem, q*low)
        se = (yy-target)**2
        rows.append(dict(case=name, step=i, mode=mode, sites=x.size, terms=terms,
                         public_rows=terms*n, weighted_columns=nnz, offsets=len(rr) if adjust else 0,
                         max_raw=peak(raw), max_delta=delta, high=np.count_nonzero(z),
                         rejected=np.count_nonzero(abs(z) > 127), changed=np.count_nonzero(yy != y),
                         over_one=np.count_nonzero(se > 1.), sse=float(se.sum()),
                         peak=math.sqrt(float(se.max()))))

    emit("old", D, x * (((1 << 31) + h) // (2*h)) * g, 1, 1024)
    emit("large", J, x*scale(r, J)*g, 1, 1024)
    emit("dense-plain", Q, x*a, ng, 1024)
    emit("dense", Q, lo*a, ng, 1024, True)
    for kind in ["one", "odd", "balanced", "naf"]:
        p = parts(g, kind)
        nnz = sum(np.count_nonzero(v) for t, v in p)
        assert np.array_equal(sum(t*v for t, v in p), g)
        info[kind+"_terms"] = len(p)
        info[kind+"_nnz"] = nnz
        info[kind+"_max"] = max(peak(v) for t, v in p)
        info[kind+"_mass"] = int(sum(abs(v) for t, v in p).max())
        aa = sum(scale(r, Q*t)*v for t, v in p)
        emit(kind, Q, lo*aa, len(p), nnz, True, peak(a-aa))
        if kind == "odd":
            emit("large-odd", J, x*sum(scale(r, J*t)*v for t, v in p), len(p), nnz)
    return rows, info


def run(name):
    here = root / name if name.startswith("p") else root / "pnext" / name
    model = here / "model" if name.startswith("p") else here.parent / "model"
    p, r = struct.unpack_from("<II", (here / "request").read_bytes())
    t = p + r - 1
    gain = np.fromfile(model, "<i4", 28*2304 + 1024).astype(np.int64)
    data = np.memmap(here / "hints", mode="r", dtype="<i2")
    x = data[:t*1024].astype(np.int64).reshape(t, 1024)
    data = data[t*1024:]
    cases, gains = [], []
    for i in range(57):
        start = (i//2)*2304 + (i%2)*1280
        rows, info = test(name, i, x, gain[start:start+1024])
        cases += rows
        gains.append(info)
        if i < 56:
            for _ in range(5 if i % 2 == 0 else 1):
                w, data, _ = tensor(data, t*1024)
            x += w
    assert len(data) == r*(1 if name == "pmax" else 2)
    return cases, gains


def summary(name, cases):
    for mode in dict.fromkeys(r["mode"] for r in cases):
        rows = [r for r in cases if r["mode"] == mode]
        def total(k):
            return sum(r[k] for r in rows)
        def largest(k):
            return max(r[k] for r in rows)
        n = total("sites")
        yield dict(case=name, mode=mode, sites=n, rms=math.sqrt(total("sse")/n),
                   peak=largest("peak"), over_one=total("over_one"), rejected=total("rejected"),
                   changed=total("changed"), high=total("high"), public_rows=total("public_rows"),
                   max_terms=largest("terms"), weighted_columns=total("weighted_columns"),
                   offsets=total("offsets"), max_delta=largest("max_delta"), max_raw=largest("max_raw"))


stats, stages, profiles = [], [], []
for name in dict.fromkeys(r["case"] for r in old):
    steps, gains = run(name)
    stages.extend(steps)
    profiles.extend(gains)
    stats += list(summary(name, steps))
    print(name, [(r["mode"], round(r["rms"], 5), round(r["peak"], 4), r["rejected"])
                 for r in stats if r["case"] == name], flush=True)
stats += list(summary("old-nine", [r for r in stages if r["case"] != "p1001"]))
save("steps", stages)
save("summary", stats)
save("gains", profiles)

"""I0474. Sufficient energy certificates for unrounded Q and K."""
import csv
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
import numpy as np

base = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(base/"research/attention"))
from measure import tensor

P, q = 2**64-59, 65437


def save(name, rows):
    with (out/(name+".csv")).open("w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def model(folder):
    p = folder/"model.safetensors"
    with p.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == (
            "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b")
        f.seek(0)
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))

    def get(i, key):
        t = header[f"model.layers.{i}.{key}.weight"]
        assert t["dtype"] == "BF16"
        a = np.memmap(p, "<u2", "r", 8+n+t["data_offsets"][0], tuple(t["shape"]))
        return (a.astype("<u4") << 16).view("<f4").astype(float)
    return get


def nearest(n, d):
    return (math.isqrt((2*n)**2//d)+1)//2


def normalize(x, g):
    d = [int(v) for v in 4*(x*x).sum(1)+4295]
    h = (x+32768) >> 16
    l = x-h*65536
    assert abs(h).max() <= 127
    v, a, mass, shift = g.copy(), np.zeros_like(x), 0, 1
    while v.any():
        b = np.where(v % 2, 2-v % 4, 0)
        mass += abs(b)
        if b.any():
            s = np.fromiter((nearest(64*q*shift, e) for e in d), np.int64)
            a += s[:, None]*b
        shift *= 2
        v = (v-b)//2
    assert mass.max() <= 5
    t = l*a
    r, c = np.nonzero(h)
    v = h[r,c]*g[c]
    t[r,c] += np.sign(v)*np.fromiter(
        (nearest(64*q*65536*int(u), d[i]) for i,u in zip(r,v)), np.int64)
    return (t+q//2)//q


def states(here, name):
    p, r = struct.unpack_from("<II", (here/"request").read_bytes())
    t = p+r-1
    data = np.memmap(here/"hints", mode="r", dtype="<i2")
    x = data[:t*1024].astype(np.int64).reshape(t, 1024)
    data = data[t*1024:]
    for i in range(28):
        yield x
        for k in range(6):
            v, data, _ = tensor(data, t*1024)
            if k >= 4:
                x += v
    assert len(data) == r*(1 if name == "pmax" else 2)


def ceilroot(v):
    return math.isqrt(v-1)+1


def norm2(w):
    # Exact dot products of two signed 16-bit pieces using binary64 GEMMs.
    assert abs(w).max() < 2**31 and w.shape[1] <= 1024
    hi = (w >> 16).astype(float)
    lo = (w % 65536).astype(float)
    z = lo@hi.T
    a = (hi@hi.T).astype(np.int64)
    c = ((a << 16)+(z+z.T).astype(np.int64))
    e = lo@lo.T
    if abs(c).max() >= 2**39:
        c = c.astype(object)
    gram = (c << 16)+e.astype(np.int64)
    return int(abs(gram).sum(1).max())


def process(i, side, bits, weights, g, ys):
    w = np.floor(weights*(1 << bits)+.5).astype(np.int64).reshape(-1,128,1024)
    assert abs(w).max() <= 32767
    large = abs(g) > 8192
    energy = (ys*ys).sum(1)
    ymax = int(abs(ys).max())
    assert ymax < 2**23
    eh = (ys[:,large]**2).sum(1)
    el = energy-eh
    for j, a in enumerate(w):
        fro = int((a*a).sum())
        geom = sum(int(v)*int(u)**2 for v,u in zip((a*a).sum(0),g))
        op, scaled = norm2(a), norm2(a*g)
        lo, hi = (norm2(a[:,m]) if m.any() else 0 for m in (~large,large))
        uncond = (32*ceilroot(geom) + 64*ceilroot(fro))**2
        sharp = (32*ceilroot(scaled) + 64*ceilroot(op))**2
        # If the nonnegative sum of two square roots exceeds the word,
        # count that row as unresolved. Keep all products as Python integers.
        cond = int(energy.max())*op
        basecap = min(uncond, sharp)
        fails = int(np.count_nonzero(energy > (P-1)//op))
        split = 0
        if fails and basecap >= P:
            for k in np.flatnonzero(energy > (P-1)//op):
                split += (ceilroot(int(el[k])*lo)+ceilroot(int(eh[k])*hi))**2 >= P
        entry = dict(layer=i, role=side, bits=bits, head=j, rows=len(ys),
                     gain=int(abs(g).max()), large=int(large.sum()), ymax=ymax,
                     energy=int(energy.max()), frob=uncond, gram=sharp, op=op, weighted=scaled,
                     conditional=cond, public_fail=fails, unresolved=split,
                     combined_fail=fails if basecap >= P else 0)
        if split:
            unsafe = ys[energy > (P-1)//op].astype(float)
            assert ymax*int(abs(a).max())*1024 < 2**53
            projected = unsafe@a.astype(float).T
            true = [sum(int(x)**2 for x in v) for v in projected]
            entry.update(checks=len(true), peak=max(true), wraps=sum(v >= P for v in true))
        else:
            entry.update(checks=0, peak=0, wraps=0)
        yield entry


if __name__ == "__main__":
    root, raw = map(Path, sys.argv[1:])
    out = base/"results/raw-head"
    out.mkdir(exist_ok=True)
    get = model(raw)
    prev = {(v["case"],int(v["step"])):v for v in csv.DictReader(
        (base/"results/small-norm/steps.csv").open()) if v["mode"] == "naf"}
    inputs = {p:states(root/p if p.startswith("p") else root/"pnext"/p,p)
              for p,k in prev if k == 0}
    records = []
    for i in range(28):
        g = np.floor(1024*get(i,"input_layernorm")+.5).astype(np.int64)
        sources = []
        for name, it in inputs.items():
            y = normalize(next(it),g)
            row = prev[name,2*i]
            assert (y.size, np.count_nonzero((y+32768) >> 16)) == (int(row["sites"]),int(row["high"]))
            sources.append(y)
        ys = np.concatenate(sources)
        for side in "qk":
            w = get(i,f"self_attn.{side}_proj")
            for bits in range(10,14):
                records.extend(process(i,side,bits,w,g,ys))
        print(i,len(ys),int(abs(ys).max()),flush=True)
    assert all(next(it, None) is None for it in inputs.values())
    save("bounds",records)
    summary = []
    for b in range(10,14):
        rows = [r for r in records if r["bits"] == b]
        s = dict(bits=b, heads=len(rows), n=sum(r["rows"] for r in rows))
        for k in ["frob", "gram", "conditional"]:
            s[k+"_fail"] = sum(r[k] >= P for r in rows)
            s[k+"_max"] = max(r[k] for r in rows)
        s.update(public_heads=sum(min(r["frob"],r["gram"]) >= P for r in rows),
                 layers=len({r["layer"] for r in rows if min(r["frob"],r["gram"]) >= P}))
        s.update({k:sum(r[k] for r in rows) for k in [
            "public_fail","combined_fail","unresolved","checks","wraps"]})
        s.update(peak=max(r["peak"] for r in rows))
        summary.append(s)
        print(s,flush=True)
    save("summary",summary)

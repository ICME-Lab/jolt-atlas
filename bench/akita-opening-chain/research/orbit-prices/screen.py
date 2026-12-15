"""I0301. Enumerate integer capacities, price aligned blocks and count actual Q10 orbits."""
import csv
import hashlib
import sys
from math import comb, isqrt
from pathlib import Path

import numpy as np

if not __debug__:
    raise RuntimeError("assertions required")
model, out = map(Path, sys.argv[1:])
results = Path(__file__).resolve().parents[2] / "results"
out.mkdir(exist_ok=True, parents=True)
V, L = 4571136, 129
target = 1 << L


def rows(path):
    with (results / path).open() as f:
        return list(csv.DictReader(f))


def save(name, data):
    with (out / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def counts(s, cap):
    # No nonzero digit fits g*k > V. All considered row counts are at least 1024.
    M = V * s // 1024
    b = 1
    while s >= 16 and (2*b+1)**s < target:
        b += 1
    if s >= 16:
        M = min(M, s*b*b)
    if s >= 128:
        M = min(M, 31)
    if cap:
        M = min(M, s*cap*cap)
    a = min(isqrt(M), cap or M)
    assert 8*a*a < 2**64-59
    w = ((2*a+1)**s).bit_length() // 8 + 1
    x = sum(2 << (8*w*j*j) for j in range(1, a+1)) + 1
    mask = (1 << (8*w*(M+1))) - 1
    for _ in range(s.bit_length()-1):
        x = x*x & mask
    buf = x.to_bytes(w*(M+1), 'little')
    t, total = L, 0
    for k in range(M+1):
        coeff = int.from_bytes(buf[k*w:(k+1)*w], 'little')
        if a == 1:
            assert coeff == comb(s, k) * 2**k
        last = total
        total += coeff
        while t and total**t >= target:
            assert last**t < target
            yield (t, k, min(isqrt(k), a), total, last, 1)
            t -= 1
        if not t:
            return
    for j in range(t, 0, -1):
        assert total**j < target
        yield (j, M, a, total, last, 0)


def make_options():
    counts_log, options = [], []
    for j in range(2, 11):
        s = 1 << j
        full = {}
        for cap in [0, 1, 2, 3]:
            prev = 0
            for t, k, a, total, last, ok in sorted(counts(s, cap)):
                counts_log.append(dict(S=s, cap=cap, t=t, k=k, A=a, count=total, below=last, ok=ok))
                if not ok:
                    continue
                if cap == 0:
                    full[t] = k
                assert k >= full[t]
                # A larger t with the same k cannot reduce any full-plane count.
                if k != prev:
                    options.append((s, t, k, a, cap))
                prev = k
    save("powers", counts_log)
    assert comb(128, 31)*2**31 >= target
    return options + [(128, 1, 31, 1, -1)]


# The projected list has d*a*m words per layer in each copy.
# Reuse the same positions in A for all t copies of a segment.
plan = next(r for r in rows("coded-rows/plans.csv")
            if (r["case"], r["log"]) == ("six", "26"))
_, D, _, pos, _, digits, bits, image_rows, _, _ = map(int, plan["geometry"].split("/"))
assert (D, pos, digits, bits, image_rows) == (1024, 8192, 1, 16, 2)
block, image = D*pos, 8*D*image_rows


def priced(name, n0, m0, layers, maximum, mass, options):
    for axis, n, m in [("R", n0, m0), ("L", m0, n0)]:
        for S, t, k, A, cap in options:
            for i in range(S.bit_length()):
                a = 1 << i
                b = S // a
                if n % a or m % b:
                    continue
                g, h = n//a, m//b
                B = 2*isqrt(V//(g*k)) + 1
                if B == 1:
                    continue
                d = 1
                while B**d < 2*maximum+1:
                    d += 1
                words = d*a*m
                if t*layers*words > 1 << 30:
                    continue
                P, Z = 16*n*b*layers, 2*t*layers*words
                assert P*Z == 32*t*d*S*n*m*layers**2
                blocks = (words+block-1)//block
                fixed, projected = layers*g*blocks*image, layers*t*blocks*image
                # A failed test after l balanced digits pays at most one more plane here.
                tail = [min(h*layers, A*A*mass//((V+1)*((B**l+1)//2)**2)) for l in range(d-1)]
                upper = h*layers + sum(tail)
                yield dict(shape=name, axis=axis, S=S, a=a, b=b, t=t, k=k, A=A, cap=cap, B=B, d=d,
                           n=n, m=m, layers=layers, g=g, h=h, P=P, Z=Z, resident=P+Z,
                           dense_terms=t*d*min(S,k)*layers*n*m, fixed=fixed, projected=projected,
                           aligned=P+Z+fixed+projected, per_digit=h*layers, max_orbits=upper,
                           max_adaptive_Z=2*t*S*upper)


def choose(name, cases):
    def key(c):
        return (c["resident"], c["dense_terms"], c["aligned"], c["A"], c["k"], c["cap"])
    tests = dict(logical=lambda c: True, first=lambda c: c["axis"]=="L" and c["b"]==1,
                 last=lambda c: c["axis"]=="R" and c["b"]==1,
                 old=lambda c: c["cap"]==-1, ternary=lambda c: c["cap"]==1,
                 one=lambda c: c["t"]==1, aligned=lambda c: True, terms=lambda c: True)
    for tag, f in tests.items():
        pool = [c for c in cases if f(c)]
        if not pool:
            continue
        def score(c):
            return (c[{"aligned":"aligned", "terms":"dense_terms"}[tag]], key(c)) if tag in ("aligned","terms") else key(c)
        yield dict(tag=tag, cases=len(pool), **min(pool, key=score))


def qwen():
    for l in range(28):
        w = np.memmap(model/f"w{l:02}.i16", mode="r", dtype="<i2", shape=(16, 1024, 1024))
        yield [w[:2].reshape(2048,1024), w[2], w[3], np.hstack(w[4:6]),
               w[6:9].reshape(3072,1024), w[9:12].reshape(3072,1024), np.hstack(w[12:15])]


def inventory():
    digest = hashlib.sha256()
    source = rows("qwen3-q10-fold.csv")
    assert len(source)==196
    stats = {k:[0,0,0] for k in ("qwen-gu","qwen-down","maverick-gu","maverick-down")}
    for l, ms in enumerate(qwen()):
        for i, w in enumerate(ms):
            row = source[l*7+i]
            shape = [int(row[k]) for k in ("layer","rows","cols","lo","hi")]
            assert [l,*w.shape,w.min(),w.max()]==shape
            digest.update(w.tobytes())
            if i>=4:
                stat = stats["qwen-gu" if i<=5 else "qwen-down"]
                stat[0] += int(w.size)
                stat[1] = max(stat[1], abs(shape[-1]), abs(shape[-2]))
                stat[2] += int(np.square(w, dtype="i8").sum())
    assert digest.hexdigest()=="2ae235a7f057ecdb56d771bf75d6d03079ae15331d241546b332900fdb01db6b"
    for row in rows("low-bit-operators/widths.csv"):
        if row["source"] in ("Wgr","Wur","Wdr"):
            stat = stats["maverick-down" if row["source"]=="Wdr" else "maverick-gu"]
            stat[0] += int(row["count"])
            stat[1] = max(stat[1], 1 << (int(row["max_width"])-1))
            stat[2] += int(row["square_sum"])
    return stats


def check_energy(w, c):
    # Support of each row is unknown. Put squared selector mass on the largest terms first.
    g,a,h,b,S,k,A,d,B = (c[k] for k in "g a h b S k A d B".split())
    n,m = w.shape
    assert (n,m)==(g*a,h*b)
    p,r = divmod(k,A*A)
    assert p < S or (p==S and not r)
    q = w.reshape(g,a,h,b).transpose(2,0,1,3).reshape(h,g,S).astype("i4")
    for depth in range(d):
        active = np.any(q!=0, axis=(1,2))
        sq = np.square(q)
        if p == S:
            bound = A*A*sq.sum((1,2),dtype="i8")
        else:
            j = S-1-p
            sq.partition(j, axis=2)
            bound = A*A*sq[:,:,j+1:].sum((1,2),dtype="i8") + r*sq[:,:,j].sum(1,dtype="i8")
        assert np.all(bound>=0) and np.array_equal(active,bound>0)
        failed = bound > V
        yield (depth, int(active.sum()), int(failed.sum()), int(bound.max(initial=0)))
        if not failed.any():
            break
        q = (q[failed]+B//2)//B
    assert not failed.any()


options = make_options()
dims = {r["shape"]:(int(r["n"]),int(r["m"])) for r in rows("coded-rows/comparison.csv")}
best, profiles, summary = [], [], []
for name, (N, maximum, mass) in inventory().items():
    n, ms = dims[name]
    layers = 28 if name.startswith("qwen") else 24
    assert n*ms==N and ms%layers==0
    cases = list(priced(name,n,ms//layers,layers,maximum,mass,options))
    best.extend(choose(name,cases))
    summary.append(dict(shape=name, n=n, m=ms//layers,layers=layers, count=N,
                        max_bound=maximum, square_sum=mass, cases=len(cases)))
    for axis in ["L","R"]:
        for j in range(2,11):
            subset = [c for c in cases if c["axis"]==axis and c["S"]==1<<j and c["cap"]==0]
            if subset:
                profiles.append(next(choose(name,subset)))
save("inputs", summary)
save("minimum", best)
save("shapes", profiles)
print("Inventory and full-plane prices checked", flush=True)
test, masks, counts_by_key = {}, [], {}
for c in best:
    if c["shape"].startswith("qwen") and c["tag"] in ("logical","first","old"):
        key = tuple(c[k] for k in "shape axis a b t k A B d".split())
        test.setdefault(key,c)
        counts_by_key.setdefault(key,[]).append(c["tag"])
for layer, ms in enumerate(qwen()):
    gu = np.vstack(ms[4:6])
    for key,c in test.items():
        w = gu if c["shape"]=="qwen-gu" else ms[6]
        for level, active, failed, peak in check_energy(w if c["axis"]=="R" else w.T,c):
            masks.append(dict(shape=c["shape"], tags="+".join(counts_by_key[key]), layer=layer,
                              level=level, active=active, split=failed, peak=peak))
save("masks",masks)
adaptive=[]
for key,c in test.items():
    tags = "+".join(counts_by_key[key])
    data = [v for v in masks if v["shape"]==c["shape"] and v["tags"]==tags]
    actual = sum(v["active"] for v in data)
    assert actual <= c["max_orbits"]
    adaptive.append(dict(shape=c["shape"],tags=tags,full=c["per_digit"]*c["d"],
                         upper=c["max_orbits"],actual=actual,adaptive_Z=2*c["S"]*c["t"]*actual,
                         low_B=c["Z"],map_bits=c["per_digit"]*c["d"]))
save("depth", adaptive)
print("Q10 orbit energies checked", flush=True)

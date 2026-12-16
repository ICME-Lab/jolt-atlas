"""I0390. Count masks and logical costs. No protocol timings."""
import csv
import hashlib
import json
import math
import os
import struct
import sys
from functools import cache
from pathlib import Path

import numpy as np

src, out = map(Path, sys.argv[1:])
base = Path(__file__).resolve().parents[2] / "results"
sys.path.insert(0, str(base.parent / "research" / "attention"))
from measure import tensor, clipped_dot

assert __debug__ and os.environ["VECLIB_MAXIMUM_THREADS"] == "1"
P = 2**64 - 59
BITS = 132
dims = [128, 256, 512, 1024]
ds = [1, 2, 4, 8, 16, 32, 64, 128, 256]
out.mkdir(exist_ok=True, parents=True)
files = []


def table(name, header):
    f = (out / (name + ".csv")).open("w", newline="")
    files.append(f)
    w = csv.writer(f, lineterminator="\n")
    w.writerow(header.split())
    return lambda *a: w.writerow(a)


def rows(p):
    with (base / p).open() as f:
        return list(csv.DictReader(f))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ndigits(B):
    n = 1
    while 3*(8**n-1)//7 < B:
        n += 1
    return n


@cache
def support(S, d):
    a = 4*(d-1)
    if S <= a:
        return None
    counts = [0]
    for j in range(a+1):
        counts.append(counts[-1]+(math.comb(a, j) << j))
    for k in range(1, S+1):
        bad = counts[min(a, k)+1]-counts[max(0, k-S+a)]
        all_words = math.comb(S, k) << k
        if bad << BITS <= all_words:
            return k, bad, all_words
    return None


def divisors(h):
    return sorted({v for i in range(1,math.isqrt(h)+1) if h%i == 0 for v in (i,h//i)})


def price():
    shell = table("shell", "S d pivot k bad_upper words")
    possible_d = sorted({d for row in rows("orbit-prices/inputs.csv")
                         for d in divisors(int(row["m"])) if d<=256})
    for S in dims:
        for d in possible_d:
            shell(S, d, 4*(d-1), *(support(S, d) or ["", "", ""]))
    assert support(256, 32)[0] == 92
    cost = table("price", "shape S d method rank ka kc z lag other_B mean_sq rms cap bits octal "
                 "logical_B shifts product terminal gram_B gram_abs image_count")
    best = table("best", "shape method rank S d logical_B other_B shifts product terminal gram_B ka kc z digits")
    for row in rows("orbit-prices/inputs.csv"):
        shape = row["shape"]
        n, h, L, B, ss = map(int, (row[k] for k in ("n", "m", "layers", "max_bound", "square_sum")))
        assert n*h*L == int(row["count"])
        opt = {}
        for S in dims:
            assert n % S == 0
            g = n//S
            ka0 = support(S, 1)[0]
            ka = ka0 if g > 1 else 1
            for d in divisors(h):
                z = S*(h//d)
                r = min(d, h//d)
                modes = [("direct", "any", 1, 1, 1)] if d == 1 else [
                    ("shared", "one", 1, d, ka0), ("shared", "full", r, d*r, ka0)]
                if d > 1 and support(S, d):
                    modes.append(("twist", "any", d, 2*d-1, support(S, d)[0]))
                for method, rank, reads, lag, kc in modes:
                    energy = ss*ka*kc
                    rms = math.sqrt(energy/(L*z))
                    cap = g*d*ka*kc*B
                    bits = cap.bit_length()+1
                    digits = ndigits(cap)
                    other = (lag-1)*S*16
                    logical = other + z*digits
                    shifts = (ka*n*h if g>1 else 0)+(kc*S*h if d>1 else 0)
                    prod, terminal = S*h*reads, z*reads
                    gram = 8*g*g*(2*d-1)*S if method=="twist" else 0
                    maxabs = S*h*B*B if gram else 0
                    assert maxabs < 1 << 63
                    cost(shape,S,d,method,rank,ka,kc,z,lag,other,energy,f"{rms:.4f}",cap,bits,digits,
                         logical,shifts,prod,terminal,gram,maxabs,g*d)
                    key = (method, rank)
                    score = (logical, shifts, prod)
                    vals = (S, d, logical, other, shifts, prod, terminal, gram, ka, kc, z, digits)
                    if key not in opt or score < opt[key][0]:
                        opt[key] = score, vals
        for key, (_, vals) in opt.items():
            best(shape, *key, *vals)
            print(shape, *key, *vals)


def trim(v):
    while v and not v[-1]:
        v.pop()
    return v


def gcd(u, v):
    while v:
        inv = pow(v[-1], -1, P)
        u = u.copy()
        while len(u) >= len(v):
            a = (u[-1]*inv) % P
            i = len(u)-len(v)
            u[i:] = [(x-a*y) % P for x, y in zip(u[i:], v)]
            trim(u)
        u, v = v, u
    return u


def profile(x, d):
    # Columns are the reversed mask polynomials. Stop at d independent columns.
    a = x.reshape(d, -1)[::-1]
    pivot, t, h = {}, -1, []
    for col in a.T:
        u = trim([int(v) % P for v in col])
        t = max(t, len(u)-1)
        if len(h) != 1:
            h = gcd(h, u)
        while u:
            n = len(u)
            if n not in pivot:
                inv = pow(u[-1], -1, P)
                pivot[n] = [(v*inv) % P for v in u]
                break
            u = trim([(v-u[-1]*w) % P for v, w in zip(u, pivot[n])])
        if len(pivot) == d:
            assert t == d-1 and len(h) == 1
            break
    r, b = len(pivot), len(h)-1
    dim = d+t-b if r else 0
    assert (not r) or (d+r-1 <= dim <= 2*d-1)
    return r, t, b, dim, d*r


def qwen():
    mask = table("masks", "layer matrix mask d columns rank t gcd lag shared")
    summary = table("ranks", "matrix mask d samples full_rank full_lag rank_min rank_max lag_min lag_max")
    check = table("q10", "layer T gu_abs down_abs gu_zero down_zero checked_down")
    seen = {}
    expected = {k: v for v,k in map(str.split, (base/"plateau-plans/sources.sha256").read_text().splitlines())}
    for f in ("request", "hints", "model"):
        assert sha(src/f) == expected["p54/"+f]
    p, r = struct.unpack_from("<II", (src/"request").read_bytes())
    t = p+r-1
    assert t == 54
    hints = np.fromfile(src/"hints", "<i2")
    hidden = hints[:1024*t].reshape(t,1024).astype(np.int64)
    hints = hints[1024*t:]
    gains = np.fromfile(src/"model", "<i4", count=28*2304).reshape(28,2304)
    silu = np.frombuffer((src/"model").read_bytes()[-1026:], "<i2").astype(np.int64)
    digest = hashlib.sha256()
    for l in range(28):
        w = np.memmap(src/f"w{l:02}.i16", mode="r", dtype="<i2", shape=(16,1024,1024))
        gu, down = w[6:12].reshape(6144,1024), np.hstack(w[12:15])
        for m in (w[:4],np.hstack(w[4:6]),gu,down):
            digest.update(m.tobytes())
        for i in range(6):
            a, hints, _ = tensor(hints, t*1024)
            if i == 4:
                hidden += a
        g = gains[l,-1024:].astype(np.int64)
        rad = (hidden**2).sum(1)*4+4295
        root = np.array([math.isqrt(int(v)) for v in rad])
        recip = (2**30+root//2)//root
        assert int(abs(hidden).max())*int(abs(g).max())*int(recip.max()) < 1 << 62
        x = (hidden*recip[:,None]*g+2**23) >> 24
        gate, up = np.split(clipped_dot(x,gu.T),2,axis=1)
        key = (gate+32768) >> 16
        act = silu[key.clip(-256,256)+256] + np.maximum(key-256,0)
        y = (act*((up+512)>>10)+8) >> 4
        assert np.array_equal((clipped_dot(y,down.T)+512)>>10,a)
        hidden += a
        check(l,t,abs(x).max(),abs(y).max(),(x==0).sum(),(y==0).sum(),a.size)
        for name, m in (("gu",x),("down",y)):
            # Product of equality factors at 2 on every padded token bit.
            coef = np.array([(-1)**(6-i.bit_count())*2**i.bit_count() for i in range(t)])
            masks = [("first",m[0]),("last",m[-1]),("token_mle",coef@m)]
            if not l:
                masks.append(("contiguous_mle",np.array([(-1)**(12-i.bit_count())*2**i.bit_count()
                                                     for i in range(m.shape[1])])))
                masks.append(("aligned_mle",masks[-1][1]))
            for tag, v in masks:
                for d in ds[1:7]:
                    data = (v.reshape(-1,d,1024//d).transpose(1,0,2).ravel()
                            if tag == "aligned_mle" else v)
                    a1,b,c,z,shared = profile(data,d)
                    if tag == "aligned_mle" or (tag == "contiguous_mle" and name == "gu"):
                        assert a1 == 1 and z == d
                    mask(l,name,tag,d,len(v)//d,a1,b,c,z,shared)
                    seen.setdefault((name,tag,d),[]).append((a1,z))
        if l == 0:
            for S,d,g in [(128,8,2),(256,32,1)]:
                verify(gu[:S*g].astype(np.int64),x[-1],S,d,g)
    assert digest.hexdigest() == "2ae235a7f057ecdb56d771bf75d6d03079ae15331d241546b332900fdb01db6b"
    assert hints.size == 2*r
    for (name,tag,d), vals in seen.items():
        u, z = map(np.array,zip(*vals))
        summary(name,tag,d,len(u),sum(u==min(d,(1024 if name=="gu" else 3072)//d)),
                sum(z==2*d-1),min(u),max(u),min(z),max(z))


def routes():
    path = base/"maverick-routes/h100"
    data = path/"routes.npy"
    ref = json.loads((path/"checked.json").read_text())
    assert sha(data) == ref["routes"] and ref["checks"] == "passed"
    a = np.load(data,allow_pickle=False)
    assert a.shape == (24,24,1024) and a.dtype == np.uint8 and a.max() < 128
    dst = table("routes", "tokens clients d samples active_min active_max active_sum full one")
    for t in (1,16,64,256,1024):
        for b in (1,24):
            for d in ds[1:8]:
                v = [len(np.unique(s[:,:t]//(128//d))) for layer in a
                     for s in np.split(layer,24//b)]
                dst(t,b,d,len(v),min(v),max(v),sum(v),v.count(d),v.count(1))


def verify(W,x,S,d,g):
    rng = np.random.default_rng(S+d)
    D = d-1
    def perm(v, power):
        j = np.arange(S)*power%(2*S)
        z = np.empty_like(v)
        z[...,j%S] = np.where(j>=S,-v,v)
        return z
    def sig(v,l):
        return perm(v,pow(P,l,2*S))
    def mul(v,b):
        # Multiplication by b on the last dimension.
        t = np.arange(S)[None,:]-np.arange(S)[:,None]
        return v @ np.where(t<0,-b[t%S],b[t%S])
    def draw(k):
        w = np.zeros(S,np.int64)
        w[rng.choice(S,k,replace=False)] = rng.choice([-1,1],k)
        return w
    def sq(v):
        return sum(int(i)**2 for i in v.ravel())
    ka = support(S,1)[0] if g>1 else 1
    kc = support(S,d)[0]
    a = [draw(ka) if g>1 else np.eye(1,S,dtype=np.int64)[0] for _ in range(g)]
    c = draw(kc)
    w = W.reshape(g,S,d,-1).transpose(0,2,3,1)
    h = W.shape[1]
    X = x.reshape(d,-1)
    B = int(abs(W).max())
    # Coefficient sums for the application, Gram and certificate fit in int64.
    assert max(h*int(abs(X).max())*B*g*ka*kc*d,
               S*h*B**2*(ka*kc*g)**2*(2*d-1)) < 1<<62
    m = sum(mul(wi,ai) for wi,ai in zip(w,a))
    z = sum(sig(mul(m[k],c),k) for k in range(d))
    lag = np.zeros((2*d-1,S),np.int64)
    for i in range(d):
        lag[D-i:D-i+d] += X[i]@m
    assert np.array_equal(lag[D],sum(mul(r,v) for r,v in zip((W@x).reshape(g,S),a)))
    left = sum(X[i]@sig(z,D-i) for i in range(d))
    right = sum(sig(mul(v,c),l) for l,v in enumerate(lag))
    assert np.array_equal(left,right) and not np.array_equal(left,right+sig(c,D))
    # Sum polynomial products by antidiagonals of the exact matrix of pair sums.
    r = np.add.outer(np.arange(S),np.arange(S)).ravel()
    assert S*h*B**2 < 1<<52
    H = np.zeros((g,g,2*d-1,S),np.int64)
    for u in range(g):
        adj = sig(perm(w[u],-1),D)
        for v in range(g):
            for i in range(d):
                for k in range(d):
                    l = D-i+k
                    mat = clipped_dot(adj[i].T, sig(w[v,k],l))
                    sums = np.bincount(r,mat.ravel(),minlength=2*S).astype(np.int64)
                    H[u,v,l] += sums[:S]-sums[S:]
    assert abs(H).max() <= S*h*B**2
    y = [mul(b,c) for b in a]
    norm = 0
    for u in range(g):
        for v in range(g):
            inner = sum(mul(hh,sig(y[v],l)) for l,hh in enumerate(H[u,v]))
            norm += int(mul(inner,sig(perm(y[u],-1),D))[0])
    assert norm == sq(z)
    identity(S,d,g,ka,kc,h,abs(x).max(),B,len(lag),z.size,abs(z).max(),sq(W),sq(z),
             norm,abs(H).max(),H.size,abs(left).max())


identity = table("identity", "S d g ka kc h Xabs Wabs lag z zabs W_sq z_sq H_sq H_abs H_entries read_abs")
price()
routes()
qwen()
for f in files:
    f.close()
print("checks passed")

"""O0370. Shortened windows and common fixed digit functions across rows."""
from collections import Counter
from functools import cache
from math import gcd
from random import Random

from coupled_direction import LO, HI, A, M, Strip, first, samples, controls, nearest, solve

R = 8192
WIDTHS = (14, 15, 16)


def window(s):
    """The exact occupied compensation interval and the old-preserving shift."""
    ds = s.ds + [s.last]
    L, U = sum(min(0, d) for d in ds), sum(max(0, d) for d in ds)
    T, b = s.K // 2, s.b
    assert s.m <= 14 and b*T >= 2*R+1+U-L
    t = (2*R+U-L+b)//b
    shifts, occupied = {}, 0
    for e, z in s.z.items():
        lo, hi = max(0, -((R+z+U)//b)), min(s.K-1, (R-z-L)//b)
        start = max(0, min(s.K-T, (R-z-L)//b+1-T))
        shifts[e] = start*(s.B//4)
        if hi < lo:
            continue
        assert start <= lo <= hi < start+T
        occupied = max(occupied, hi+1-lo)
        # At either limiting compensation, realize the interval intersection
        # by flipping bits from smallest to largest signed displacement.
        for k in (lo, hi):
            h = z+L+b*k
            for d in ds:
                if h < -R:
                    h += abs(d)
            assert abs(h) <= R
    assert 0 < occupied <= t <= T
    return shifts, (s.B//4)*t, (s.B//4)*occupied


@cache
def parts(n, maxlen=16):
    if not n:
        return ((),)
    return tuple((i,)+tail for i in range(1, min(n, maxlen)+1)
                 for tail in parts(n-i, i))


# The tail is implicit in the address. Every other block costs one function.
PARTS = {n: sorted(parts(n), key=lambda p: (len(p), p)) for n in WIDTHS}
RES = [(i, q, [(j, q[:k]+q[k+1:]) for k, j in enumerate(q)
               if not k or q[k-1] != j]) for i in range(1, 15) for q in parts(i)]


@cache
def compatible(n, q):
    need = Counter(q)
    return sum(1 << i for i, p in enumerate(PARTS[n]) if need <= Counter(p+(1, 1)))


def data(a, b):
    v = -pow(a, -1, b)
    mid = lambda t: t*v-b*nearest(t*v, b)
    steps = [mid(1 << i) for i in range(15)]
    first_m = max(2, (b-1).bit_length())
    last = {m: mid(2*((a-1)//2)+1-(1 << m)) for m in range(first_m, 15)}
    return steps, last


def best_digits(steps):
    best = {(): (0, ())}
    for m, q, remove in RES:
        best[q] = min((best[p][0]+((1 << j)-1)*abs(steps[m-j]), best[p][1]+(j,))
                      for j, p in remove)
    return best


def prices(a, b, select=None):
    steps, last = data(a, b)
    best = best_digits(steps)
    allowed = {n: 0 for n in WIDTHS}
    candidates = []
    for m, end in last.items():
        for q in parts(m):
            cost, order = best[q]
            need = 2*R+1+cost+abs(end)
            for n in WIDTHS:
                if b*(1 << (n+2-m)) < need:
                    continue
                allowed[n] |= compatible(n, q)
                if select and n == 15 and compatible(n, q) & (1 << select[0]):
                    candidates.append((m, need, order))
    if select:
        return min(candidates)
    # With fixed contiguous outputs from the first word, w supplies bits 0,1.
    # Enumerate the 2^11 choices of internal cuts before the implicit top 3 bits.
    mask = 0
    for m, end in last.items():
        room = b*(1 << (17-m))-2*R-1-abs(end)-abs(steps[0])-abs(steps[1])
        if room < 0:
            continue
        for i, p in PREFIX[m]:
            if sum(((1 << (k-j))-1)*abs(steps[j]) for j, k in p) <= room:
                mask |= i
    return allowed, mask


CUTS = sorted([tuple([j for j in range(3, 14) if k >> (j-3) & 1]+[14])
               for k in range(1 << 11)], key=lambda c: (len(c), c))


def prefix(m):
    p = Counter()
    for i, c in enumerate(CUTS):
        if m == 2 or m in c:
            z = (2,)+tuple(d for d in c if d <= m)
            p[tuple(zip(z, z[1:]))] |= 1 << i
    return tuple((i, c) for c, i in p.items())


PREFIX = {m: prefix(m) for m in range(2, 15)}


def stress():
    for j in range(3, 15):
        for b in sorted({(1 << (j-1))+1, (1 << (j-1))+2, 3 << (j-2), (1 << j)-1}):
            for q in (2, 3, 4, 5, 7):
                for v in range(b//q-2, b//q+3):
                    if gcd(v, b) != 1:
                        continue
                    for scale in range(760000000, 760000002):
                        yield scale*b-pow(v, -1, b), b


def least(mask):
    assert mask
    return (mask & -mask).bit_length()-1


def summarize(pairs):
    pools = {n: (1 << len(PARTS[n]))-1 for n in WIDTHS}
    common = (1 << len(CUTS))-1
    row = {n: Counter() for n in WIDTHS}
    for a, b in pairs:
        ok, mask = prices(a, b)
        common &= mask
        for n in WIDTHS:
            pools[n] &= ok[n]
            row[n][len(PARTS[n][least(ok[n])])-1 if ok[n] else None] += 1
    print("contiguous", CUTS[least(common)], "feasible", common.bit_count())
    for n in WIDTHS:
        choices = pools[n]
        print("payload", n+32, "row counts", dict(row[n]), "fixed",
              PARTS[n][least(choices)] if choices else None, "feasible", choices.bit_count())
    return least(pools[15])


class Permuted:
    """Independent digit layout with a common multiset of fixed functions."""
    def __init__(self, s, index):
        self.a, self.b, self.E = a, b, E = s.a, s.b, s.E
        m, need, order = prices(a, b, (index,))
        self.m, self.K = m, 1 << (17-m)
        self.W = (1 << m)+(8190*65536-1)*b
        self.jump = 2*s.half+1-self.W
        self.f = s.half
        assert 0 < self.jump <= self.W and self.K*b >= need
        steps, last = data(a, b)
        self.end = last[m]
        self.lengths = (1, 1)+PARTS[15][index]
        available = list(range(len(self.lengths)))
        self.map = []
        i = 0
        for j in order:
            idx = next(k for k in available if self.lengths[k] == j)
            available.remove(idx)
            self.map.append((idx, j, i, steps[i]))
            i += j
        self.comp = available
        assert i == m and sum(self.lengths[j] for j in available) == 17-m
        disps = [((1 << length)-1)*d for _, length, _, d in self.map]+[self.end]
        assert need == 2*R+1+sum(map(abs, disps))
        v = -pow(a, -1, b)
        anchor = lambda y, x: x-(x-v*y)%b
        self.keys = s.keys
        self.z = {0: anchor(-self.f, b-1-R-sum(max(0, d) for d in disps))}
        for e in set(self.keys)-{0}:
            y = e*(a//2)
            if E == 0:
                z = anchor(y, -R+b-1)
            elif e*E > 0:
                z = anchor(y, (E < 0)+b-1)
            else:
                z = anchor(y, -int(E < 0))-b*(self.K-1)
            self.z[e] = z-(sum(disps) if e > 0 else 0)

    def encode(self, x, h):
        y = self.b*x-self.a*h
        e = int(2*y == self.a)-int(2*y == -self.a)
        val = y-e+self.f
        t = int(val >= self.W)
        rest = val-t*self.jump
        j = min(rest//self.b, 8190*65536-1)
        r = rest-j*self.b
        assert 0 <= r < (1 << self.m)
        g, l = divmod(j, 65536)
        if e:
            assert g == (0 if e < 0 else 8189)
            g = 8190+int(e > 0)
        digits = [0]*len(self.lengths)
        d = self.end*t
        for idx, length, i, step in self.map:
            digits[idx] = r >> i & ((1 << length)-1)
            d += step*digits[idx]
        k, rem = divmod(h-self.z[e]-d, self.b)
        assert not rem and 0 <= k < self.K
        for idx in self.comp:
            k, digits[idx] = divmod(k, 1 << self.lengths[idx])
        assert k == 0
        u = 0
        for i in reversed(range(2, len(digits))):
            u = (u << self.lengths[i])+digits[i]
        return u, digits[0]+2*digits[1]+4*t+8*g, l

    def decode(self, u, w, l):
        assert 0 <= u < 32768 and 0 <= w < 65536 and 0 <= l < 65536
        g, t = w >> 3, (w >> 2) & 1
        e = self.keys[g]
        hi = g-8190*(g == 8190)-2*(g == 8191)
        digits = [w & 1, (w >> 1) & 1]
        for length in self.lengths[2:-1]:
            u, val = divmod(u, 1 << length)
            digits.append(val)
        digits.append(u)
        k = 0
        for idx in reversed(self.comp):
            k = (k << self.lengths[idx])+digits[idx]
        r, h = 0, self.z[e]+self.b*k+self.end*t
        for idx, _, i, d in self.map:
            r += digits[idx] << i
            h += d*digits[idx]
        y = r+self.b*(65536*hi+l)+self.jump*t-self.f+e
        x, rem = divmod(y+self.a*h, self.b)
        assert not rem and abs(h) <= 2*self.b*self.K <= 524288
        assert -self.a < 2*y or (2*y == -self.a and self.E*(2*h-1) <= 0)
        assert 2*y < self.a or (2*y == self.a and self.E*(2*h+1) > 0)
        return x, h


def main():
    rows, pairs = [], []
    for name, xs in [(None, r) for r in samples()]+list(controls()):
        hs, N, D = solve(xs)
        if LO*D <= N < HI*D:
            s = Strip(*first(N, D, R-1))
            rows.append((name, xs, hs, N, D, s))
            pairs.append((s.a, s.b))
    assert len(rows) == 517
    print("original", len(pairs))
    index = summarize(pairs)
    extra = sorted(set(stress()))
    print("plus public controls", len(extra))
    summarize(pairs+extra)

    rng = Random(5010)
    stats, counts = [], Counter()
    for label, xs, hs, N, D, s in rows:
        shifts, size, occupied = window(s)
        p = Permuted(s, index)
        tags = Counter()
        sq = prod = 0
        for x, h in zip(xs, hs):
            u, w, l = s.encode(x, h)
            e = s.keys[w//8]
            tags[e] += 1
            r = u-shifts[e]
            assert 0 <= r < 32768 and s.decode(r+shifts[e], w, l) == (x, h)
            xx, hh = p.decode(*p.encode(x, h))
            assert (xx, hh) == (x, h)
            sq += hh*hh
            prod += xx*hh
            u, w, l = rng.randrange(32768), rng.randrange(65536), rng.randrange(65536)
            shift = shifts[s.keys[w//8]]
            x0, h0 = s.decode(u, w, l)
            x1, h1 = s.decode(u+shift, w, l)
            v = shift//(s.B//4)
            assert (x1, h1) == (x0+s.a*v, h0+s.b*v)
            for typ, (a, b) in (("shift", (x1, h1)), ("perm", p.decode(u, w, l))):
                counts[typ] += 1
                if abs(b) <= R-1:
                    assert nearest(D*a, N) == b and abs(a) <= 2**44
                    counts[typ+" inside"] += 1
        assert sq % M == D-A and 2*(prod % M) == N
        if label:
            print(label, sorted(tags.items()))
        else:
            counts["changed m"] += p.m != s.m
            stats.append(dict(b=s.b, m=s.m, required=size, occupied=occupied,
                              bits=(size-1).bit_length(), actual=(occupied-1).bit_length()))
    print("counts", dict(counts))
    for key in stats[0]:
        z = sorted(t[key] for t in stats)
        print(key, z[0], z[255], z[-1], sum(z), sorted(Counter(z).items()) if key in
              ("bits", "actual") else "")


if __name__ == "__main__":
    main()

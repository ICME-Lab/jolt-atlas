"""O0369. Signed strip coverage, full-width rows and a price for grouped outputs."""
from collections import Counter
from itertools import product
from math import gcd
from random import Random
from near_ratio import samples, controls, first
from shift_cell import nearest, solve, A, M

H = 8208
LO, HI = 720995226, 805224406


def grouped(m, b, ds, room):
    # Partition bits 2..m-1 into contiguous blocks. No switching inside a block.
    best = [{0: 0}]+[{} for _ in range(m-2)]
    for i in range(m-2):
        for j in range(i+1, m-1):
            cost = ((1 << (j-i))-1)*abs(ds[i+2])
            for n, v in best[i].items():
                if v+cost <= room:
                    best[j][n+1] = min(best[j].get(n+1, room+1), v+cost)
    return min(best[-1])


class Strip:
    def __init__(self, a, b, E, cap=H, num=8190, unit=65536):
        self.a, self.b, self.E, self.cap = a, b, E, cap
        self.num, self.unit = num, unit
        self.Q = num*unit
        self.half = (a-1)//2
        self.m = max(2, (b-1).bit_length())
        self.B = 1 << self.m
        self.W = self.B+(self.Q-1)*b
        self.s = 2*self.half+1-self.W
        assert 0 < self.s <= self.W and self.B >= b
        v = -pow(a, -1, b)
        mid = lambda s: s*v-b*nearest(s*v, b)
        self.ds = [mid(1 << j) for j in range(self.m)]
        self.last = mid(self.s)
        all_steps = self.ds+[self.last]
        self.span = sum(map(abs, all_steps))
        need = (2*cap+self.span+b)//b
        self.K = (1 << (18-self.m)) if cap == H else need
        assert self.K >= need and self.span <= 6*b
        self.n0, self.n1 = self.B*self.K//4, 8*(num+2)
        self.blocks = grouped(self.m, b, self.ds, b*self.K-2*cap-1
                              -abs(self.last)-sum(map(abs, self.ds[:2])))
        # E=0 and even a allows only the lower half tie.
        self.keys = [0]*num+[-int(a%2 == 0), int(a%2 == 0 and E != 0)]
        anchor = lambda y, x: x-(x-v*y)%b
        U = sum(max(0, t) for t in all_steps)
        self.z = {0: anchor(-self.half, b-1-cap-U)}
        for e in set(self.keys)-{0}:
            y = e*(a//2)
            if E == 0:
                z = anchor(y, -cap+b-1)
            elif e*E > 0:
                z = anchor(y, (E < 0)+b-1)
            else:
                z = anchor(y, -int(E < 0))-b*(self.K-1)
            self.z[e] = z - (sum(all_steps) if e == 1 else 0)
        self.raw = max(abs(z+minmax+b*k) for z in self.z.values()
                       for minmax, k in ((U-self.span, 0), (U, self.K-1)))
        assert self.raw <= 2*b*self.K

    def move(self, r, t):
        return self.last*t+sum(d for i, d in enumerate(self.ds) if r >> i & 1)

    def encode(self, x, h):
        a, b = self.a, self.b
        y = b*x-a*h
        e = int(2*y == a)-int(2*y == -a)
        val = y-e+self.half
        t = int(val >= self.W)
        rest = val-self.s*t
        j = min(rest//b, self.Q-1)
        r = rest-b*j
        assert 0 <= r < self.B and 0 <= j < self.Q
        h0 = self.z[e]+self.move(r, t)
        k, rem = divmod(h-h0, b)
        assert rem == 0 and 0 <= k < self.K
        g, l = divmod(j, self.unit)
        if e:
            assert g == (0 if e < 0 else self.num-1)
            g = self.num+int(e > 0)
        return k*(self.B//4)+r//4, r%4+4*t+8*g, l

    def decode(self, u, w, l):
        assert 0 <= u < self.n0 and 0 <= w < self.n1 and 0 <= l < self.unit
        k, r = divmod(u, self.B//4)
        g, t = w//8, w//4 % 2
        e = self.keys[g]
        idx = g-self.num*(g == self.num)-2*(g == self.num+1)
        r = 4*r+w%4
        h = self.z[e]+self.move(r, t)+self.b*k
        y0 = r+self.b*self.unit*idx+self.s*t-self.half+e
        base, rem = divmod(y0+self.a*h, self.b)
        assert not rem and abs(h) <= self.raw
        y = y0+self.b*l
        assert -self.a < 2*y or (2*y == -self.a and self.E*(2*h-1) <= 0)
        assert 2*y < self.a or (2*y == self.a and self.E*(2*h+1) > 0)
        return base+l, h


def exhaustive():
    hits = Counter()
    cap = 3
    for b in range(1, 2*cap+2):
        W = (1 << max(2, (b-1).bit_length()))+3*b
        for a, E in product(range(W+1, 2*W+2), (-1, 0, 1)):
            if gcd(a, b) != 1 or not W < 2*((a-1)//2)+1 <= 2*W:
                continue
            D = 8*b+(-pow(a, -1, b)*E)%b
            N = (a*D+E)//b
            assert b*N-a*D == E and (2*cap+1)*abs(E) < D
            p = Strip(a, b, E, cap, 2, 2)
            hits["plans"] += 1
            pairs = set()
            for u, w, l in product(range(p.n0), range(p.n1), range(p.unit)):
                x, h = p.decode(u, w, l)
                hits["words"] += 1
                if abs(h) <= cap:
                    pairs.add((x, h))
                    assert nearest(D*x, N) == h
            limit = (cap+1)*N//D+1
            ref = {(x, nearest(D*x, N)) for x in range(-limit, limit+1)
                   if abs(nearest(D*x, N)) <= cap}
            assert pairs == ref
            for x, h in ref:
                assert p.decode(*p.encode(x, h)) == (x, h)
                hits["pairs"] += 1
                hits["short ties"] += 2*abs(b*x-a*h) == a
    print("small", dict(hits))


def rows():
    rng = Random(4966)
    stats, modes, copies, used = [], Counter(), Counter(), Counter()
    for label, xs in [(None, r) for r in samples()]+list(controls()):
        hs, N, D = solve(xs)
        if not LO*D <= N < HI*D:
            assert label is not None
            continue
        a, b, E = first(N, D, H)
        s = Strip(a, b, E)
        assert s.n0 == s.n1 == s.unit == 65536
        words = [s.encode(x, h) for x, h in zip(xs, hs)]
        decoded = [s.decode(*row) for row in words]
        assert list(zip(xs, hs)) == decoded
        assert D-A == sum(h*h for _, h in decoded) % M
        assert N == 2*(sum(x*h for x, h in decoded) % M)
        for _ in xs:
            u, w, l = (rng.randrange(65536) for _ in range(3))
            x, h = s.decode(u, w, l)
            if abs(h) <= H:
                assert nearest(D*x, N) == h and abs(x) <= 2**44
                used["in box"] += 1
            used["arbitrary"] += 1
        tags = Counter(s.keys[w//8] for _, w, _ in words)
        if label:
            print(label, a, b, E, sorted(tags.items()))
            continue
        copies.update(tags)
        modes[s.blocks] += 1
        stats.append(dict(b=b, m=s.m, raw=s.raw, spread_ppm=s.span*10**6//b,
                          expansion=s.m-2, blocks=s.blocks,
                          room=b*s.K-2*H-1-s.span,
                          possible=(2*H+1+s.span+b-1)//b))
    assert len(stats) == 512
    print("rows", len(stats), "tags", dict(copies), "probes", dict(used))
    for v in stats[0]:
        z = sorted(row[v] for row in stats)
        print(v, "min lower-median max sum", z[0], z[255], z[-1], sum(z))
    print("active u blocks", sorted(modes.items()))


if __name__ == "__main__":
    exhaustive()
    rows()

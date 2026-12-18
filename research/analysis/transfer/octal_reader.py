"""O0371. Joint octal reader, exact synthetic rows and affine probes."""
from collections import Counter
from itertools import product
from math import gcd
from random import Random

from address_window import (Permuted, R, data, stress, LO, HI, A, M,
                            first, samples, controls, nearest, solve)

B = 760000000
WORD = 65536
BASES = [(1, 1), (1, 2), (1, 3), (2, 1), (16, 1), (8, 1), (64, 1), (512, 1), (4096, 1)]


def fixed(x):
    return (x & 1, x//2 & 1, x//4 & 1, int(x//8 == 8190), int(x//8 == 8191),
            x//8 & 7, x//64 & 7, x//512 & 7)


class Octal(Permuted):
    """Use O0370's encoding with a fixed octal layout and a new reader."""
    def __init__(self, a, b, E):
        self.a, self.b, self.E = a, b, E
        self.f = (a-1)//2
        self.m = m = max(2, (b-1).bit_length())
        d, e = divmod(m, 3)
        self.C, self.L, self.F = 8**d, 2**e, 4//2**e
        self.K = 1 << (18-m)
        self.W = (1 << m)+(8190*WORD-1)*b
        self.jump = 2*self.f+1-self.W
        assert 0 < self.jump <= self.W and m <= 14
        step, last = data(a, b)
        self.end = last[m]
        self.lengths = (1, 1, 3, 3, 3, 3, 4)
        self.map = ([(i, 1, i, step[i]) for i in range(e)] +
                    [(2+j, 3, e+3*j, step[e+3*j]) for j in range(d)])
        self.comp = list(range(e, 2))+list(range(2+d, 7))
        disps = [((1 << j)-1)*v for _, j, _, v in self.map]+[self.end]
        self.room = b*self.K-2*R-1-sum(map(abs, disps))
        assert self.room >= 0
        v = -pow(a, -1, b)
        anchor = lambda y, x: x-(x-v*y)%b
        self.keys = [0]*8190+[-int(a%2 == 0), int(a%2 == 0 and E != 0)]
        self.z = {0: anchor(-self.f, b-1-R-sum(max(0, v) for v in disps))}
        for flag in set(self.keys)-{0}:
            y = flag*(a//2)
            if E == 0:
                z = anchor(y, -R+b-1)
            elif flag*E > 0:
                z = anchor(y, int(E < 0)+b-1)
            else:
                z = anchor(y, -int(E < 0))-b*(self.K-1)
            self.z[flag] = z-(sum(disps) if flag > 0 else 0)

    def read(self, u, w, l):
        a, b, C, L, F = self.a, self.b, self.C, self.L, self.F
        assert 0 <= u < WORD and 0 <= w < WORD and 0 <= l < WORD
        i, j, t, p, q, *_ = fixed(w)
        f, g, h, _, _, *octals = fixed(u)
        digs = [i, j, f+2*g+4*h]+octals
        t0, u0, step = 0, 0, self.end*t
        for k, length, off, coef in self.map:
            if length == 1:
                t0 += digs[k] << off
            else:
                u0 += digs[k] << (3*(k-2))
            step += coef*digs[k]
        branch = p*self.keys[-2]+q*self.keys[-1]
        z0 = self.z[0]
        base = z0+(self.z[self.keys[-2]]-z0)*p+(self.z[self.keys[-1]]-z0)*q
        bank = 8192*(w-i-2*j-4*t)-WORD*(8190*p+2*q)
        def affine(alpha, beta):
            D = alpha*b+beta*a
            z = C*(D*b*(i+2*j)+(L*beta-D*b)*t0)+L*(D*b*F*u+(C*beta*L-D*b*F)*u0)
            z += L*C*(D*(base+step)+beta*(branch+b*bank+self.jump*t-self.f+b*l))
            out, rem = divmod(z, L*C*b)
            assert rem == 0
            return out
        x, h = affine(0, 1), affine(1, 0)
        y = b*x-a*h
        assert abs(h) <= 2*b*self.K <= 524288
        assert -a < 2*y or (2*y == -a and self.E*(2*h-1) <= 0)
        assert 2*y < a or (2*y == a and self.E*(2*h+1) > 0)
        g = w//8
        r = (w%4)%L+L*(u%C)
        k = (w%4)//L+F*(u//C)
        assert y == r+b*(WORD*(g-8190*p-2*q)+l)+self.jump*t-self.f+branch
        assert h == base+b*k+self.end*t+sum(coef*((r >> pos) % (1 << j))
                                             for _, j, pos, coef in self.map)
        return x, h


def determinant(a):
    # Fraction-free row elimination on exact integers.
    a = [list(row) for row in a]
    n = len(a)
    sign = prev = 1
    for i in range(n-1):
        k = next(j for j in range(i, n) if a[j][i])
        if k != i:
            a[i], a[k] = a[k], a[i]
            sign *= -1
        pivot = a[i][i]
        for j in range(i+1, n):
            for k in range(i+1, n):
                q, r = divmod(pivot*a[j][k]-a[j][i]*a[i][k], prev)
                assert r == 0
                a[j][k] = q
        prev = pivot
    return a[-1][-1]*sign


def main():
    rows = [(None, xs) for xs in samples()]+list(controls())
    rows += [("obstruction", [8191*B+371142, 127*B, 15*B, 4*B, 2*B, B+448]+[0]*1018)]
    rows += [(i, [(B*b+v)*R//b]+[0]*1023) for i, (b, v) in enumerate(BASES)]
    rng, cnt, plans = Random(5062), Counter(), []
    for label, xs in rows:
        hs, N, D = solve(xs)
        if not LO*D <= N < HI*D:
            continue
        p = Octal(*first(N, D, R-1))
        if type(label) is int:
            b, v = BASES[label]
            assert (p.a, p.b, p.E) == (B*b+v, b, 0) and hs[0] == R
            plans.append(p)
        cnt["rows"] += 1
        sq = dot = 0
        for x, h in zip(xs, hs):
            u, w, l = p.encode(x, h)
            assert p.read(u, w, l) == (x, h)
            cnt["honest"] += 1
            cnt["copy", p.keys[w//8]] += 1
            sq += h*h
            dot += x*h
            y, k = p.read(*(rng.randrange(WORD) for _ in range(3)))
            cnt["random"] += 1
            if abs(k) < R:
                assert nearest(D*y, N) == k and abs(y) <= 2**44
                cnt["inner"] += 1
        assert sq%M == D-A and 2*(dot%M) == N
        if label == "obstruction":
            print(label, p.a, p.b, p.E, "slack", p.room)
    assert cnt["rows"] == 527
    print("full", dict(cnt))
    probes = (0, 1, 2, 4, 8, 64, 512, 4096, 65520, 65528)
    last = (0, 1, 3, 4, 7, 65519, 65520, 65523, 65524, 65527, 65528, 65531, 65532, 65535)
    pairs = sorted(set(stress()))
    slack = []
    for (a, b), E in product(pairs, (-1, 0, 1)):
        p = Octal(a, b, E)
        slack.append(p.room)
        for u, w, l in product(probes+(65535,), last, (0, 65535)):
            p.read(u, w, l)
    print("scale controls", len(pairs), "plans", len(slack), "extreme triples",
          len(slack)*(len(probes)+1)*len(last)*2, "minimum slack", min(slack))
    # Remove constants by subtracting the zero read, and the address by
    # keeping its own row. Observe only the residual at each probe.
    def residual(p, u, w):
        x, h = p.read(u, w, 0)
        return p.b*x-p.a*h+p.f
    def matrix(k, ps, qs, points):
        a = [list(points)]
        a += [[residual(p, i, 0) for i in points] for p in ps]
        a += [[residual(p, 0, i) for i in points] for p in qs]
        assert all(len(row) == len(a) for row in a)
        det = abs(determinant(a))
        assert det > 0 and det & (det-1) == 0 and gcd(det, M) == 1
        print(k, "extra functions", len(points)-1, "absolute determinant", det, "bits", det.bit_length()-1)
    matrix("first", plans[5:], [], (1, 8, 64, 512, 4096))
    matrix("second", [], plans[:5], (1, 2, 4, 8, 65520, 65528))
    matrix("shared", plans[6:], plans[:5], probes[1:])


if __name__ == "__main__":
    main()

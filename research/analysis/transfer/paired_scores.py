"""O0373. Exact arithmetic, run under CPython from research/. No model files."""
from collections import Counter
from itertools import product
from math import prod
from random import Random

P, W, R, N = 2**64 - 59, 65536, 8192, 8191
rng = Random(5273)


def word(u):
    m = min(u // 3, 21844)
    return m, u - 3 * m


def slacks(e, g):
    for s in range(W):
        t = (8 * (s - 32768) + 8) % 17 - 8
        m = 1810 + (s - 32768 - 15 * t) // 17
        b = 4352 * (s - 32768)
        z = 36992 * m + 65280 * max(t, 0) if 0 <= m <= 3620 else max(b, 0)
        v, w = e - z, g - z + b
        if 0 <= v < W and 0 <= w < W:
            return s, v, w
    raise ValueError((e, g))


def make(d, entries):
    a = d - 1
    t = 268431360 // d
    assert 0 <= t <= 2457 and 109222 <= d <= 3340646626
    c, r = next((c, (d - W - 21844*c) // 3) for c in range((d-W)//21844, -1, -1)
                if (d - W - 21844*c) % 3 == 0)
    assert 0 <= r <= W and 0 <= c <= W + 2*r and W + 21844*c + 3*r == d
    cells = []
    for x, count in entries:
        h, k = (x + d//2)//d, (x + a//2)//a
        z = 3*(h + 10922) + k - h + 1
        assert 0 <= z < W and word(z) == (10922 + h, k - h + 1)
        rem = x + d//2 - d*h
        u, l = next((u, rem-c*m-r*j) for u in range(W) for m, j in [word(u)]
                    if 0 <= rem-c*m-r*j < W)
        assert abs(x) <= 2**62 and 0 <= l < W
        cells.append((count, x, h, k))
    assert sum(n for n, *_ in cells) == 1024
    H = sum(n*h*h for n, _, h, _ in cells)
    K = sum(n*k*k for n, _, _, k in cells)
    D = R**2 + K
    num = sum(2*n*x*k for n, x, _, k in cells)
    assert a*D < num <= d*D
    assert all((D*x + num//2)//num == k for _, x, _, k in cells)
    e = d * (R**2 + H) - sum(2*n*x*h for n, x, h, _ in cells)
    g = num - a*D - 1
    slacks(e, g)
    changes = sum(n for n, _, h, k in cells if h != k)
    loss = min(a - abs(2*(x-a*k)) for _, x, _, k in cells)
    allowance = 511*t//512
    u = (d*R**2 - e) * pow(d, -1, P) % P
    v = a * (a*R**2 + g + 1) * pow(d, -2, P) % P
    samples = [(n, x*pow(d, -1, P) % P, h, a*k*pow(d, -1, P) % P) for n, x, h, k in cells]
    print("d changes e g minloss H plan", d, changes, e, g, loss, H, (c, r))
    return samples, u, v, H, allowance


def rows():
    yield make(800000000, [(800000000*256, 512), (-800000000*256, 512)])
    yield make(799999999, [(799999999*8192, 1), (0, 1023)])
    a = 65 * 262655 - 1
    yield make(a+1, [(a//2*(2*h+1)+65, n) for h, n in [(254, 255), (255, 3), (256, 766)]])
    a = 800000000
    yield make(a+1, [(a//2*(2*h+1)+b, n) for h, b, n in
                     [(255, 1, 512), (256, 1, 510), (256, 3, 1), (256, -1027, 1)]])


def complement(w):
    return tuple(2-x for x in w)


def labels():
    all_words = [w for w in product(range(3), repeat=11) if sum(w) == 11]
    pairs = [w[1:] for w in all_words if w < complement(w)]
    assert len(all_words) == 25653 and len(pairs) == 12826
    assert len(set(pairs + list(map(complement, pairs)) + [(1,)*10])) == 25653
    rng.shuffle(pairs)
    return pairs[:N]


def weights(q, i, w, ternary):
    if ternary:
        A, B, C = [prod(x for x, s in zip(q, w) if s == j) % P for j in (2, 0, 1)]
        end = lambda v: prod(x**s for x, s in zip(q, v)) % P
        left, right = end(w), end(complement(w))
    else:
        A, B = [prod(x if (i >> j & 1) == bit else 1-x for j, x in enumerate(q)) % P
                for bit in (1, 0)]
        C, left, right = 1, A*A % P, B*B % P
    assert left == C*A*A % P and right == C*B*B % P
    return A, B, C, left, right


def project(q, ternary, batch, words):
    M = prod(q) % P if ternary else prod(x*(1-x) for x in q) % P
    energy = sum(row[3] for row in batch)
    clean, noisy, diagonal, hidden = -energy*M, -(energy-11)*M, 11*M, 0
    for i, ((cells, u, v, _, _), w) in enumerate(zip(batch, words)):
        A, B, C, left, right = weights(q, i, w, ternary)
        assert C*A*B % P == M
        value = C*sum(n * (A*h-(A+B)*k) * ((A+B)*(2*y-k)-A*h) for n, y, h, k in cells)
        alpha, beta = C*A*(A+B), -C*(A+B)**2
        clean += value-alpha*u-beta*v
        du, dv = 17*i+3, 7*i-14
        noisy += value-alpha*(u-du)-beta*(v-dv)
        diagonal += left*(du-dv)-right*dv+M*(du-2*dv)
        hidden += (alpha % P == 0) + (beta % P == 0)
    assert clean % P == 0 and noisy % P == diagonal % P
    print("variables centre_zero invisible_single_errors noisy", len(q), int(M == 0),
          hidden + int(M == 0), noisy % P)


types = list(rows())
batch = [types[i % len(types)] for i in range(N)]
guard = sum(h-66847232+t for _, _, _, h, t in batch)
cap = sum(524288+t for *_, t in batch)
assert 0 <= guard <= cap < 2**32
print("group", N, "guard", guard, "cap", cap)
words = labels()
print("degree counts", sorted(Counter(map(sum, words+list(map(complement, words)))).items()))
for ternary in [False, True]:
    n = 10 if ternary else 14
    q = [rng.randrange(1, P) for _ in range(n)]
    for point in (q, [0]+q[1:], [1]*n):
        project(point, ternary, batch, words)

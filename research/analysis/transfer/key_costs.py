"""O0374. Exact support counts and a full integer control with one difficult slot."""
from itertools import combinations, islice
from math import comb
from random import Random

P = 2**64 - 59
Q = P * P
E = 67371520
N = 1024


def least(f):
    a, b = 0, 1
    while not f(b):
        a, b = b, b * 2
    while a + 1 < b:
        m = (a + b) // 2
        if f(m):
            b = m
        else:
            a = m
    assert f(b) and not f(b - 1)
    return b


def radius(d):
    K = (2**27 - 2) // 2**d
    L = K - 1 if d == 1 else K if d == 2 else 16383 * 2**(13 - d)
    assert L <= K and 2**d * K <= 134217726
    return L


def slots(d, l):
    t = 2**d
    return least(lambda b: Q * 2**l * (t - 1)**b <= 2 * t**b)


def choose(n, d, fixed=False):
    L = radius(d)
    sites = n * N
    keys = least(lambda a: comb(a, d) >= sites)
    for l in range((sites - 1).bit_length() + 1):
        b = slots(d, l)
        w = (sites + (1 << l) - 1) >> l
        if fixed:
            assert l == 0 and n * 262656 <= 2 * L
        elif b * w * n * E > (2 * L)**2:
            continue
        return l, w, b, keys, b * keys, 2 * sites + 3 * n + 2 * b
    return None


def screen():
    print("mode rows d l load slots keys bits range_positions")
    for d in range(1, 7):
        n = 2 * radius(d) // 262656
        print("fixed", n, d, *choose(n, d, True))
        for k in range(32, -1, -1):
            rows = 1 << k
            l = k + 10
            if slots(d, l) * rows * E <= (2 * radius(d))**2:
                print("cube", rows, d, *choose(rows, d))
                break
    for rows in (512, 1024, 4096, 16384):
        for d in range(1, 7):
            plan = choose(rows, d)
            if plan:
                print("bucket", rows, d, *plan)


def row(odd):
    d = 800000000
    h = [256] * 512 + [257] * 512
    h[512] -= odd
    x = [d * a - d // 2 for a in h]
    x[513] += odd * (256 * d // 257)
    scores = []
    for t in (d, d - 1):
        assert [(v + t // 2) // t for v in x] == h
        scores.append(sum(a * (2 * v - t * a) for v, a in zip(x, h)) - t * 8192**2)
    assert -512 <= scores[0] <= 0 < scores[1] and max(x) < 2**62
    print("row", odd, scores, sum(h), sum(a * a for a in h))
    return h


def encode(y):
    i, j = divmod(y + 33554431, 8191)
    a, b = i if i < 8192 else 16383, j + 1
    hi = lambda t: t - 8191 * (t // 8192)
    step = lambda t: int(t == 16383) - int(t == 0)
    assert 0 <= a < 16384 and 0 <= b < 16384
    assert 8191 * hi(a) + hi(b) - step(b) - 1 - 33554431 == y


def control():
    n = 1024
    l, w, b, M, bits, count = choose(n, 2)
    assert (l, w, b, M, bits, count) == (13, 128, 338, 1449, 489762, 2100900)
    h = row(0) * (n - 1) + row(1)
    parity = sum(h) % 2
    assert parity == 1 and sum(h) - parity > 2 * radius(2)
    rng = Random(5434)
    keys = [1 | (rng.getrandbits(b - 1) << 1) for _ in range(M)]
    tags = list(islice(combinations(range(M), 2), n * N))
    # Expand each key bit to a byte once. The intersection counts are at most 128.
    spread = [int.from_bytes(bytes((k >> u) & 1 for u in range(b)), "little") for k in keys]
    x = []
    for start in range(0, len(h), w):
        ones = sum(spread[i] & spread[j] for i, j in tags[start:start+w])
        t = h[start + 1]
        v = [t * (2 * c - w) for c in ones.to_bytes(b, "little")]
        if h[start] != t:
            assert start == len(h) - 512 and h[start] == t - 1
            i, j = tags[start]
            v = [a - (2 * ((keys[i] & keys[j]) >> u & 1) - 1) for u, a in enumerate(v)]
        x.append(v)
    mass = lambda z: sum(t * t for a in z for t in a)
    e = mass(x)
    assert e <= w * b * n * E
    idx = 0
    trace = [e]
    while len(x) != 1:
        k = len(x) // 2
        side = [[a + c for a, c in zip(s, t)] for s, t in zip(x[:k], x[k:])]
        val = mass(side)
        idx = 2 * idx + (val > e)
        if val > e:
            side = [[a - c for a, c in zip(s, t)] for s, t in zip(x[:k], x[k:])]
            assert mass(side) == 2 * e - val
            val = 2 * e - val
        assert val <= e
        x, e = side, val
        trace.append(e)
    z, = x
    y = [(v - parity) // 2 for v in z]
    assert len(trace) == l + 1 and all(2 * a + parity == v for a, v in zip(y, z))
    for a in y:
        encode(a)
    # Recompute from the original, unexpanded tags by transposing one dense linear form.
    weights = [rng.randrange(P) for _ in range(b)]
    tables = []
    for i in range(0, b, 8):
        table = [0]
        for a in weights[i:i+8]:
            table += [t + a for t in table]
        tables.append(table)
    bias = sum(weights)
    ans = 0
    for p, (i, j) in enumerate(tags):
        mask = (keys[i] & keys[j]).to_bytes(len(tables), "little")
        s = 1 - 2 * (((p // w) & idx).bit_count() % 2)
        ans += s * h[p] * (2 * sum(t[v] for t, v in zip(tables, mask)) - bias)
    assert ans == sum(v * a for v, a in zip(z, weights))
    assert (ans * ((P + 1) // 2) - sum(a * (v + parity * ((P + 1) // 2))
            for a, v in zip(weights, y))) % P == 0
    print("mass", trace)
    print("unselected, index, response 0, min, max, transposed mod P",
          (sum(h) - parity) // 2, idx, y[0], min(y), max(y), ans % P)


screen()
control()

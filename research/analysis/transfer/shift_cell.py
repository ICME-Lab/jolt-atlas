"""O0367. Signed interval and packet checks on synthetic integers only."""
from collections import Counter
from math import isqrt
from random import Random


def nearest(n, d):
    return (2 * n + d) // (2 * d)


def start(p, q, c, B, h, u, V):
    a = 2 * ((p - c * q) * h - q * B * u)
    lo, hi = -((p - a) // (2 * q)), -((-a - p) // (2 * q))
    return max(lo, min(-V, hi - 2 * V))


def intervals():
    cases = Counter()
    V = 2
    for q in range(1, 8):
        for p in range(4 * q, 12 * q + 1):
            c = nearest(p, q)
            for h in range(-3, 4):
                for u in range(-6, 7):
                    for B in range(1, 4):
                        s = start(p, q, c, B, h, u, V)
                        base = c * h + B * u
                        cases["cells"] += 1
                        for l in range(s, s + 2 * V):
                            assert nearest(q * (base + l), p) == h
                        for l in range(-V, V):
                            hit = nearest(q * (base + l), p) == h
                            assert hit == (s <= l < s + 2 * V)
                            cases["admitted"] += hit
                            e = 2 * (q * (base + l) - p * h)
                            cases["lower_ties"] += e == -p
                            cases["upper_ties"] += e == p
                            if hit:
                                assert abs(s + V) < 2 * V
                        cases["moved"] += s != -V
    print("small", dict(cases))


A, H, K, V, M = 2**26, 8192, 32774, 32768, 2**64 - 59


def solve(xs):
    p, q = isqrt(sum(x * x for x in xs) // A) + 1, 1
    seen = set()
    while True:
        hs = tuple(nearest(x * q, p) for x in xs)
        n, d = 2 * sum(x * h for x, h in zip(xs, hs)), A + sum(h * h for h in hs)
        if n * q == d * p:
            return hs, n, d
        assert n > 0 and hs not in seen
        seen.add(hs)
        p, q = n, d


def packet(xs):
    hs, p, q = solve(xs)
    assert 720995226 * q <= p < 805224406 * q
    assert 0 < q <= 2 * A + 262656
    c, B = nearest(p, q), nearest(p, 2 * K * q)
    assert abs(2 * (p - c * q)) <= q
    assert 11000 <= B <= 12284 and abs(c - 2 * B * K) <= K
    # Orient adjacent choices to start at the smallest weighted sum.
    digits = []
    for x, h in zip(xs, hs):
        z = 2 * K * (q * x - p * h)
        assert abs(h) <= H and -p * K <= z < p * K
        f = z // p if h >= 0 else -((-z) // p)
        digits.append((h, f, z != f * p))
    t = K * (q - 2 * A) + sum(h * f for h, f, _ in digits)
    assert t <= 0
    count = moved = ties = 0
    total = 0
    for i, (h, f, choice) in enumerate(digits):
        u = f
        if choice and t < 0 and abs(t + abs(h)) <= -t:
            t += abs(h)
            u += 1 if h >= 0 else -1
        x = xs[i]
        l = x - c * h - B * u
        assert abs(u) <= K and abs(l) < V
        total += h * (K * h + u)
        s = -V
        if not -V <= u < V:
            s = start(p, q, c, B, h, u, V)
            assert abs(s + V) < 2 * V
            count += 1
            moved += s != -V
        assert s <= l < s + 2 * V
        ties += 2 * (q * x - p * h) == -p
        assert abs(x) <= 2**62 and (x - c * h - B * u - l) % M == 0
    assert -H // 2 <= t <= H // 2 and (total - K * A - t) % M == 0
    assert (2 * q * sum(x * h for x, h in zip(xs, hs)) - p * (A + sum(h * h for h in hs))) % M == 0
    return count, moved, ties, t


def rows():
    rng = Random(4879)
    counts, shifts, moments = Counter(), Counter(), []
    half = 0
    for _ in range(512):
        vec = [rng.randint(-10**12, 10**12) for _ in range(1024)]
        scale = isqrt(sum(v * v for v in vec))
        xs = [nearest(v * H * 760000000, scale) for v in vec]
        k, move, ties, t = packet(xs)
        counts[k] += 1
        shifts[move] += 1
        half += ties
        moments.append(abs(t))
    print("hist", sorted(counts.items()), "moves", sorted(shifts.items()), "ties", half,
          "max |t|", max(moments), "zero", moments.count(0))
    print("directory bits", sum((11 + min(10 * k, 1024) + 19 * k) * n for k, n in counts.items()))
    B = 11600
    c = 2 * K * B
    for name, pair in [
        ("all ties", (c * 256 - c // 2, -c * 256 - c // 2)),
        ("strict first", (c * 256 + c // 2 - 1, c * 256 - c // 2 + 1)),
        ("strict second", (c * 257 - c // 2 + 255, c * 255 + c // 2 - 257)),
    ]:
        print(name, packet(pair * 512))


if __name__ == "__main__":
    intervals()
    rows()

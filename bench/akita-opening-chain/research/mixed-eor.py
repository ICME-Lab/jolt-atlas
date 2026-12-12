"""Algebra check for a rectangular version of Akita §3.7. No PCS or Fiat-Shamir."""

from random import Random

p = 2**64 - 59
rng = Random(1983)


def rand(d):
    return tuple(rng.randrange(p) for _ in range(d))


def add(a, b):
    return tuple((x + y) % p for x, y in zip(a, b))


def scale(a, x):
    return tuple(y * x % p for y in a)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b)) % p


def mul(a, b):
    d = len(a)
    assert d == len(b)
    t = [0] * (2 * d - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            t[i + j] += x * y
    if d == 2:
        t[0] += 2 * t[2]
    else:
        for i in (4, 3):
            t[i - 3] += t[i]
            t[i - 2] += t[i]
    return tuple(x % p for x in t[:d])


def pair(x):
    return (add((1,) + (0,) * (len(x) - 1), scale(x, -1)), x)


def eqtable(r):
    a = [(1,) + (0,) * (len(r[0]) - 1)]
    for x in r:
        a = [mul(t, u) for u in pair(x) for t in a]
    return a


def total(xs):
    return tuple(sum(v) % p for v in zip(*xs))


def project(coords, weights):
    return total(scale(w, x) for w, x in zip(weights, coords))


def factor(r, rho, weights):
    # Basis of K over F, with L-valued coefficients. Multiply by
    # (1-r_i) tensor (1-rho_i) + r_i tensor rho_i.
    e = [(1, 0), (0, 0), (0, 0)]
    for a, b in zip(r, rho):
        terms = [[] for _ in range(3)]
        for x, y in zip(pair(a), pair(b)):
            for i, z in enumerate(e):
                basis = tuple(int(i == j) for j in range(3))
                for j, c in enumerate(mul(basis, x)):
                    terms[j].append(scale(mul(z, y), c))
        e = list(map(total, terms))
    return total(mul(w, x) for w, x in zip(weights, e))


def check(n):
    h = rand(3)
    r = [rand(3) for _ in range(n)]
    f = [rand(2) for _ in range(1 << n)]  # adjacent base entries packed in L
    a = eqtable(r)
    s = [total(scale(t, v[j]) for t, v in zip(a, f)) for j in range(2)]

    def recombine(cols):
        return total(mul(t, x) for t, x in zip(pair(h), cols))

    v = total(scale(t, x) for t, x in zip(eqtable([h] + r), sum(map(list, f), [])))
    assert recombine(s) == v
    weights = [(1, 0), rand(2), rand(2)]

    def claim(cols):
        return total(mul(w, row) for w, row in zip(weights, zip(*cols)))

    c = claim(s)
    # Change both partials while preserving the original evaluation.
    u, t = pair(h)
    bad = [add(s[0], t), add(s[1], scale(u, -1))]
    assert recombine(bad) == v and claim(bad) != c
    g = f
    b = [project(x, weights) for x in a]
    rho = []

    def fold(table, x):
        u, t = pair(x)
        return [add(mul(u, l), mul(t, r)) for l, r in zip(table[::2], table[1::2])]

    for _ in r:

        def msg(x):
            return total(mul(l, y) for l, y in zip(fold(b, x), fold(g, x)))

        m0, m1, m2 = [msg((i, 0)) for i in range(3)]
        assert add(m0, m1) == c
        x = rand(2)
        rho.append(x)
        d = add(m1, scale(m0, -1))
        q = scale(add(add(m2, scale(m1, -2)), m0), (p + 1) // 2)
        c = add(m0, mul(x, add(d, mul(add(x, (-1, 0)), q))))
        b, g = fold(b, x), fold(g, x)
    z = factor(r, rho, weights)
    assert z == b[0] and z != (0, 0)
    assert c == mul(z, g[0]) and c != mul(z, add(g[0], (1, 0)))
    assert g[0] == total(mul(t, x) for t, x in zip(eqtable(rho), f))


for n in (1, 2, 4, 8, 10):
    for _ in range(8):
        check(n)
    print(
        f"base_entries={2 << n} rounds={n} cases=8 rectangular_factor=ok partial_changes=8 terminal_changes=8"
    )

"""Independent dense identity tests for projected linear forms, without a PCS."""

from runpy import run_path
from pathlib import Path

base = run_path(str(Path(__file__).with_name("mixed-eor.py")))
p, rand, mul, add, total, scale, project, eqtable = (
    base[k] for k in ("p", "rand", "mul", "add", "total", "scale", "project", "eqtable")
)


def conj(z):
    return (z[0], -z[1] % p)


def inner(a, b):
    assert len(a) == len(b)
    return total(mul(x, y) for x, y in zip(a, b))


def test(a, f):
    # a contains arbitrary cubic coefficients. f contains base scalars.
    t = total(scale(x, y) for x, y in zip(a, f))
    g = list(zip(f[::2], f[1::2]))
    rows = [[x[i] for x in a[j::2]] for j in range(2) for i in range(3)]
    partials = [total(scale(x, y) for x, y in zip(g, row)) for row in rows]
    assert t == tuple((partials[i][0] + partials[i + 3][1]) % p for i in range(3))
    w = [(1, 0)] + [rand(2) for _ in range(5)]
    assert inner(partials, w) == inner(g, [project(c, w) for c in zip(*rows)])
    c = [project(x, w[:3]) for x in a]
    u = project(t, w[:3])
    assert u == inner(c, [(x, 0) for x in f])
    half = (p + 1) // 2
    inv_b = (0, half)

    def blend(sign):
        return [
            scale(add(x, scale(mul(y, inv_b), sign)), half)
            for x, y in zip(c[::2], c[1::2])
        ]

    assert u == add(inner(blend(1), g), inner(blend(-1), list(map(conj, g))))
    rho = [rand(2) for _ in range(len(g).bit_length() - 1)]
    # b/(1+b) = 2-b for b²=2.
    for r in (rho, list(map(conj, rho))):
        z = inner(eqtable([(2, p - 1)] + r), [(x, 0) for x in f])
        assert mul((1, 1), z) == inner(eqtable(r), g)
    assert inner(eqtable(rho), list(map(conj, g))) == conj(
        inner(eqtable(list(map(conj, rho))), g)
    )
    return t


for n in (4, 8, 16, 32, 64, 128):
    a = [rand(3) for _ in range(n)]
    for i in range(n):
        assert test(a, [int(i == j) for j in range(n)]) == a[i]
    for _ in range(8):
        # Linearize cubic witness limbs with the multiplication matrix.
        w = [rand(3) for _ in range(n)]
        cols = [mul(x, b) for x in a for b in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]]
        extra = 4 * n - len(cols)
        assert test(
            cols + [(0, 0, 0)] * extra, [v for x in w for v in x] + [0] * extra
        ) == inner(a, w)
    print(
        f"arbitrary_coefficients={n} basis_cases={n} cubic_witness_cases=8 all_modes=ok"
    )


# Live-prefix geometric row MLE over K tensor L, as a triple of L coefficients.
def plus(x, y):
    return [add(a, b) for a, b in zip(x, y)]


def step(x, c, r):
    return [
        total(mul(scale(v, a), r) for v, a in zip(x, col))
        for col in zip(*(mul(c, u) for u in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]))
    ]


def prefix(c, z, m):
    unit = (1, 0, 0)
    whole = [(1, 0), (0, 0), (0, 0)]
    part = [(0, 0)] * 3
    for i, x in enumerate(z):
        left, right = base["pair"](x)
        low = step(whole, unit, left)
        part = (
            plus(low, step(part, c, right)) if (m >> i) & 1 else step(part, unit, left)
        )
        whole = plus(low, step(whole, c, right))
        c = mul(c, c)
    return whole if m == 1 << len(z) else part


for bits, live in [(15, 21846), (14, 10923)]:
    z = [rand(2) for _ in range(bits)]
    eq = eqtable(z)
    for x in [rand(3), (0, 0, 0), (p - 1, 0, 0)]:
        v = (1, 0, 0)
        ref = [(0, 0)] * 3
        cases = {0, 1, live - 1, live, live + 1, len(eq) - 1, len(eq)}
        for i in range(len(eq) + 1):
            if i in cases:
                assert prefix(x, z, i) == ref
            if i < len(eq):
                ref = plus(ref, [scale(eq[i], a) for a in v])
                v = mul(v, x)
    print(f"row_bits={bits} live={live} prefix_checks={len(cases) * 3} tensor=ok")

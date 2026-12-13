"""Check the annihilator for queries to the original base table.
For arbitrary linear decoding, include the conjugates of every query.
"""
from pathlib import Path
from runpy import run_path

f = run_path(str(Path(__file__).with_name("mixed-eor.py")))
p, rand, mul, add, scale, project = (
    f[k] for k in ("p", "rand", "mul", "add", "scale", "project")
)


def bar(a):
    return a[0], -a[1] % p


# Coefficients in K tensor L represented by a+b*sqrt(2), a,b in K.
one, zero = (1, 0, 0), (0, 0, 0)
for n in [4, 5, 16, 22, 23, 24, 26, 28]:
    m = (n - 2) // 2
    for case in range(16):
        r = [rand(3) for _ in range(n)]
        if case == 0:
            r = [(0, 1, 0)] * n
        assert all(x[1:] != (0, 0) for x in r)
        w = [(1, 0), rand(2), rand(2)]
        points = [[rand(2) for _ in range(n)] for _ in range(m)]
        points += [[bar(x) for x in z] for z in points]
        # P(X) = product_i (X_i - points[i][i]).
        a, b = one, zero
        for i, z in enumerate(points):
            x, y = z[i]
            k = add(r[i], scale(one, -x))
            a, b = add(mul(a, k), scale(b, -2*y)), add(mul(b, k), scale(a, -y))
        assert a != zero or b != zero
        for z in points:
            evaluation = (1, 0)
            for i, q in enumerate(points):
                evaluation = mul(evaluation, add(z[i], scale(q[i], -1)))
            assert evaluation == (0, 0)
        u, v = r[-2:]
        images = []
        for c in (one, u, v, mul(u, v)):
            images.append(add(project(mul(a, c), w), mul((0, 1), project(mul(b, c), w))))
        assert any(t != (0, 0) for t in images)
    print(f"bits={n} distinct_sites_tested={m} minimum_original_table_sites={m+1} cases=16 passed")

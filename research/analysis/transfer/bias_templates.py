"""I0680. Independently reconstruct the accepted multipliers from the Lean tables."""
from pathlib import Path
from ast import literal_eval

text = (Path(__file__).parents[2] / "Akita" / "BiasTemplates.lean").read_text()
B = 24
P = 2**64-59


def table(name):
    raw = text.split("def "+name+" :", 1)[1].split(":=", 1)[1].split("\n\n", 1)[0]
    return literal_eval(raw)


pure = table("witness")
other = [table("table"+str(i)) for i in (1, 2, 3)]
assert len(pure) == 57 and all(0 <= r < 2**1050 for r in pure)
assert all(len(r) == 23 for r in other)

for case, s, X, Y in [(0, 0, 0, 18800051), (1, 1, 6050, 36803),
                      (2, 2, 779625, 1428), (3, 1, 77, 640043)]:
    rx = ry = 0
    for a in range(-1429, 1421):
        if case == 0:
            i, j = divmod(a+1429, 50)
            k, v = ((pure[i] >> (21*j)) % 2**21) - 2**20, 0
        else:
            t, i = divmod(a+11, 23)
            k, v = other[case-1][i]
            v += t
        n = s+13
        base = a*sum(B**i for i in range(n))
        z, e = divmod(k*P - base - v, B**s)
        assert e == 0
        total = base+v
        for j in range(s, n):
            z, digit = divmod(z, B)
            assert 0 <= digit <= 8
            total += digit*B**j
        assert total + z*B**n == k*P and abs(v) <= X and abs(z) <= Y
        rx, ry = max(rx, abs(v)), max(ry, abs(z))
    print(f"profile={case} max=({rx},{ry}) available=({X},{Y})")

cases = [0]*4
for k in range(2850):
    for r in range(2849-k, 2850):
        low, mid, top = 2849-r, k+r-2849, 2849-k
        assert low+mid+top == 2849 and min(low, mid, top) >= 0
        if k < 15:
            assert min(11*top, 11*r) >= 31185 and 31185*25 == 779625
            c = 2
        elif k < 2300:
            assert 11*r >= 6050 and mid+23*low >= 15
            assert 24*(1428+11*k)-1429 >= 36803
            c = 1
        elif r >= 7:
            assert mid+23*low >= 15 and 11*r >= 77
            assert 24*(1428+11*k)-1429 >= 640043
            c = 3
        else:
            assert min(k, low) >= 2843 and 576*(1428+11*k)-1429*25 >= 18800051
            c = 0
        cases[c] += 1
print("arrangements", cases, sum(cases))

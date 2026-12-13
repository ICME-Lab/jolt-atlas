"""Integer identities and disclosure tests, not a zero-knowledge implementation."""

from itertools import product
from random import Random

rng = Random(1091)
D = 1 << 32
G = D * D - D + 1
A = 2**64 - 59
C = 2**18
m = 1532920
cap = m * 2047 * (D - 1)
offset = 2155905152
# g selects one row. psi selects systematic column 0. Two models agree at the
# claimed entry but differ by a single 1 in column 1. Every parity point differs.
omega = pow(7, (G - 1) // (4 * C), G)
a = pow(omega, 4, G)
assert pow(a, C, G) == 1 and pow(a, C // 2, G) != 1
parity = [pow(omega, 2 + 4 * i, G) for i in range(147364)]
assert all(x != a and pow(x, C, G) != 1 for x in parity)


def delta(x):
    return a * (pow(x, C, G) - 1) * pow((x - a) * C, -1, G) % G


assert delta(1) == 0 and all(delta(x) != 0 for x in parity)
print("same Eval, distinct T-derived values at every one of", len(parity), "parity positions")


# Secret bridge to the cubic base coordinates. Reduce powers of D via D^2=D-1.
def coeff(shift):
    u, v = [(1, 0), (0, 1), (-1, 1), (-1, 0)][shift // 32]
    return u << (shift % 32), v << (shift % 32)


W = [(d, l, h, coeff(11 * d + 32 * (l + h))) for d, l, h in product(range(6), range(2), range(2))]
bounds = [(2 + sum(abs(t[i]) for _, _, _, t in W)) * (D - 1) for i in (0, 1)]
qmax = (bounds[0] + D * bounds[1]) // G
tmax = (bounds[0] + qmax) // D
L = max(qmax, tmax).bit_length()
lim = 1 << L
assert max(bounds) + lim * (D + 1) < min(A, G)
for i in range(1000):
    t = [rng.randrange(cap + 1) for _ in range(12)] if i else [cap] * 12
    corr = rng.randrange(G) if i else G - 1
    y = (sum(t[2 * d + l] << (11 * d + 32 * l) for d, l in product(range(6), range(2))) - corr) % G
    z = [
        sum(((t[2 * d + l] >> (32 * h)) % D) * a[j] for d, l, h, a in W)
        - ((corr >> (32 * j)) % D)
        - ((y >> (32 * j)) % D)
        for j in (0, 1)
    ]
    assert all(abs(z[j]) <= bounds[j] for j in (0, 1))
    q = (z[0] + D * z[1]) // G
    carry = (z[0] - q) // D
    assert abs(q) < lim and abs(carry) < lim
    assert z[0] == q + D * carry and z[1] == (D - 1) * q - carry
print(
    "carry identities=1000",
    bounds,
    qmax,
    tmax,
    "signed magnitude bits",
    L,
    "worst residual",
    max(bounds) + lim * (D + 1),
)
# Size of the common response interval. The same bounded low/high chunks
# must be range-checked in both commitments before any challenge.
n = 199 * 3 * 2
R = 1 << 62
for bits in (8, 10, 12):
    H = n * ((1 << bits) - 1) * (D - 1)
    assert H < R and R + H < min(A, G)
    reps = (128 + bits - 1) // bits
    print(
        "challenge bits, repetitions, equality bits, H, honest acceptance",
        bits,
        reps,
        bits * reps,
        H,
        round((1 - H / R) ** reps, 9),
    )
# Exhaust an instance including every possible pair of unequal malicious pad residues.
# x in {0,1}^2, e in {0,1,2,3}^2, H=6, R=12, p=19,23.
worst = 0
for a, b in product(product(range(2), repeat=2), repeat=2):
    if a == b:
        continue
    counts = {}
    for e in product(range(4), repeat=2):
        va = sum(x * y for x, y in zip(a, e))
        vb = sum(x * y for x, y in zip(b, e))
        for z in range(6, 12):
            key = ((z - va) % 19, (z - vb) % 23)
            counts[key] = counts.get(key, 0) + 1
    worst = max(worst, max(counts.values()))
for val in range(7):
    assert [r + val for r in range(12) if 6 <= r + val < 12] == list(range(6, 12))
assert worst == 4
print("toy maximum false matches", worst, "of 16, conditional honest distributions equal")
# One shared response is safe only with a fresh independent pad. Reusing it
# for two independent weighted sums reveals the exact difference.
assert (113 + 31) - (113 + 19) == 31 - 19
print("pad reuse leaks the difference")

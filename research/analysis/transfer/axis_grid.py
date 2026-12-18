"""Finite example for I0665 and I0666. Exact integer arithmetic only."""

from itertools import combinations
from math import gcd, prod


G, M, D = 256, 256, 2**23
BIAS = D // 2
LIMIT = 127
LOW, HIGH = -LIMIT * M, LIMIT * M
WIDTH = HIGH - LOW
T = 3, -2, 1
rows = [(v, 7) for v in range(-LIMIT, LIMIT + 1) for _ in range(3)] + [(0, 13)]
B = [(v, -v, max(-127, 2 * (v // 2))) for v, _ in rows]
A = [a for _, a in rows]
W = [tuple(G * b + a - t for b, t in zip(row, T)) for a, row in zip(A, B)]


def mixed(i, k, j, b):
    return W[i][j] - W[k][j] - W[i][b] + W[k][b]


def row_at(u):
    q, r = divmod(u, M)
    for v, mass in ((q, M - r), (q + 1, r)):
        for c in range(3):
            take = min(LIMIT, mass)
            if take:
                i = 3 * (v + LIMIT) + c
                assert rows[i] == (v, 7)
                yield i, take
            mass -= take
        assert mass == 0


def check(row):
    assert len(dict(row)) == len(row) and sum(x for i, x in row) == M
    assert all(0 < x <= LIMIT for i, x in row)
    common, tail = divmod(sum(x * A[i] for i, x in row) + BIAS, G)
    result = []
    for j, t in enumerate(T):
        z = sum(x * W[i][j] for i, x in row)
        u = sum(x * B[i][j] for i, x in row)
        y, r = divmod(common + u - t, D // G)
        assert divmod(z + BIAS, D) == (y, G * r + tail)
        result.append((u, z, y))
    return result[0]


def period(moduli, stride):
    p = prod(moduli)
    assert all(2 <= m <= 256 for m in moduli)
    assert all(gcd(i, j) == 1 for i, j in combinations(moduli, 2))
    return p // gcd(p, stride)


assert len(rows) * 128**2 < 2**31
assert max(abs(e) for row in B for e in row) == LIMIT
assert max(map(abs, A)) <= LIMIT
assert min(map(min, W)) >= -(2**15) and max(map(max, W)) < 2**15
assert abs(mixed(0, len(rows) - 2, 0, 1)) == 2 * G * 254
assert abs(mixed(3 * 127, 3 * 128, 0, 2)) == G
print(f"inputs={len(rows)} outputs={len(T)} mass={M} constant-prior-width={WIDTH}")
print(f"max-stride={G} min-reduced-width=254 reduced-absolute-sum-cap={M * LIMIT}")

# Every u in the necessary lower bound occurs with one and the same prior.
answers = {}
for u in range(LOW, HIGH + 1):
    val, z, y = check(list(row_at(u)))
    assert val == u and z == (7 - T[0]) * M + G * u
    answers[u] = y
assert answers[LOW] != answers[HIGH]
# The offset can vary on other admissible rows.
for k in range(128):
    row = [(len(rows) - 1, k), (0, 127), (1, 127 - k), (2, 2)]
    check([(i, x) for i, x in row if x])
print(f"attainable={len(answers)} rounded={sorted(set(answers.values()))} extra-counts=128")

# Certificates concern pairwise coprime, complete, one-GEMM channels only.
# For at most three direct channels, even the three largest distinct
# integers are too small. No coprimality assumption is needed for that bound.
assert 256 * 255 * 254 <= G * WIDTH < period((256, 255, 253, 251), 1)
pair = max((period(ms, G), ms) for ms in combinations(range(2, 257), 2) if gcd(*ms) == 1)
assert pair[0] <= WIDTH < period((255, 253, 7), G)
assert 256 <= WIDTH < period((256, 255), 1)
v = LOW + pair[0]
assert answers[LOW] != answers[v] and (G * (v - LOW)) % prod(pair[1]) == 0
print(f"best-raw-pair={pair[1]} effective={pair[0]} alias=({LOW},{v})")
print("dense-interval=4 raw-progression=3 reduced-residues=2 exact-accumulator=1")
print(f"remainder-widths={D.bit_length()-1} per output -> "
      f"{G.bit_length()-1} once + {(D//G).bit_length()-1} per output")

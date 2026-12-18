"""O0366. Exact enumeration and dimension-only arithmetic, no model data."""

from itertools import product
from math import isqrt


def ones(budget, d):
    """Maximal integer mass for d unit rewards at triangular cost <= budget."""
    if not d:
        return 0
    j = (1 + isqrt(1 + 4 * (budget // d))) // 2
    return d * j + (budget - d * j * (j - 1)) // (2 * j)


def formula(P, Q, M, d, negative):
    k = 1 + P // (Q * M)
    excess = Q * k * (2 * M - (k + 1) * d) - P
    return excess > 0 or (excess == 0 and negative)


def small():
    words = projections = tests = 0
    for n in range(1, 5):
        for P, Q in [(p, 1) for p in range(1, 13)] + [(1, 2), (13, 4), (17, 3)]:
            # One more layer than required by Q |h| (|h|-1) <= P.
            radius = isqrt(P // Q) + 2
            valid = []
            for row in product(range(-radius, radius + 1), repeat=n):
                energy = sum(x * x for x in row)
                mass = sum(map(abs, row))
                e = P - Q * energy
                if abs(e) > Q * mass or e == Q * mass and max(row) > 0:
                    continue
                if e == -Q * mass and min(row) < 0:
                    continue
                p = 2 * Q * mass
                x = [p * y + e * ((y > 0) - (y < 0)) for y in row]
                assert p > 0 and all((2 * xi + p) // (2 * p) == y for xi, y in zip(x, row))
                assert 2 * Q * sum(xi * y for xi, y in zip(x, row)) == p * (P + Q * energy)
                valid.append(row)
            words += len(valid)
            for w in product((-1, 0, 1), repeat=n):
                d = sum(map(abs, w))
                plus = w.count(1)
                top = max(ones((P - 1) // Q, d), ones(P // Q, plus))
                low = max(ones((P - 1) // Q, d), ones(P // Q, d - plus))
                high_full = low_full = high_part = low_part = 0
                for h in valid:
                    v = [wi * hi for wi, hi in zip(w, h)]
                    total = sum(v)
                    positive = sum(x for x in v if x > 0)
                    high_full = max(high_full, total)
                    low_full = max(low_full, -total)
                    high_part = max(high_part, positive)
                    low_part = max(low_part, positive - total)
                assert (top, low) == (high_full, low_full) == (high_part, low_part)
                projections += 1
                for M in range(1, 17):
                    assert formula(P, Q, M, d, plus < d) == (top < M and low <= M)
                    tests += 1
    print("shell words, columns, signed decisions", words, projections, tests)


def surveys():
    # For all-positive live coefficients the positive extent is the worst absolute extent.
    print("n b M | independent, norm, exact live limit | exact signed extrema at full support")
    for n, b in ((8, 1), (1024, 256), (2560, 256), (1024, 1024)):
        A = n * b * b
        mass = ones(A, n)
        cap = ones(A, 1)
        energy = A + mass
        for r in range(max(1, cap.bit_length() - 1), mass.bit_length() + 1):
            M = 1 << r
            geometric = min(n, (M - 1) // cap)
            norm = min(n, (M * M - 1) // energy)
            exact = max(d for d in range(n + 1) if formula(A, 1, M, d, False))
            assert all((d <= exact) == (ones(A, d) < M) for d in range(n + 1))
            assert exact >= max(geometric, norm)
            print(n, b, M, "|", geometric, norm, exact, "|", -ones(A - 1, n), mass)
    print("n b | support counts saving a bit over norm, over box, sign sensitive")
    for n, b in ((8, 1), (1024, 1), (1024, 8), (1024, 256), (2560, 256), (1024, 1024)):
        A = n * b * b
        energy = A + ones(A, n)
        box = ones(A, 1)
        norm_gain = box_gain = sign = 0
        for d in range(1, n + 1):
            upper = ones(A, d)
            closed = upper.bit_length()
            norm_gain += closed < isqrt(d * energy).bit_length()
            box_gain += closed < (d * box).bit_length()
            top = max(ones(A - 1, d), ones(A, d - 1))
            low = max(ones(A - 1, d), ones(A, 1))
            sign += max(top, low - 1).bit_length() < closed
        print(n, b, "|", norm_gain, box_gain, sign)


if __name__ == "__main__":
    small()
    surveys()

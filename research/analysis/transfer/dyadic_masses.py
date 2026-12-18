"""I0670. All positive masses on the selected columns, using exact integers."""

from fractions import Fraction
from itertools import product
from math import ceil

from dyadic_rows import R, B, A, T, dot, X


def insert(table, key, lo, hi):
    low, high = table.get(key, (lo, hi))
    table[key] = min(lo, low), max(hi, high)


def join(a, b, d):
    out = {}
    for i, (l, u) in a.items():
        for j, (v, w) in b.items():
            insert(out, (i+j) % d, l+v, u+w)
    return out


def bounds(r, w, m):
    # Include the bias in every symbol. Total bias is 4m for the candidate.
    d = 8*m
    units = {}
    for a, b in zip(r, w):
        e = a-4*b
        insert(units, (b+4) % d, e, e)
    k, acc = m, {0: (0, 0)}
    while k:
        if k % 2:
            acc = join(acc, units, d)
        k //= 2
        if k:
            units = join(units, units, d)
    low = min(4*t+l for t, (l, u) in acc.items())
    high = max(4*t+u for t, (l, u) in acc.items())
    return low, high, len(acc)


def cuts(r, w):
    # Endpoints must agree to use the large-mass threshold test below.
    c = [(a+16)//32 for a in r]
    assert c == [(a+4)//8 for a in w]
    for i, j in product(range(4), repeat=2):
        for k in range(c[i]+1, c[j]+1):
            a = Fraction(32*k-16-r[i], r[j]-r[i])
            b = Fraction(8*k-4-w[i], w[j]-w[i])
            assert 0 < a <= 1 and 0 < b <= 1
            if a != b:
                yield abs(a-b), i, j, k, min(a, b), max(a, b)


def check(r, w, j):
    events = list(cuts(r, w))
    gap, i, l, k, a, b = max(events)
    cap = ceil(1/gap)
    print(f"column={j} separation: ({i},{l}) threshold={k} interval=[{a},{b}) "
          f"cutoff={cap}")
    valid = set()
    for m in range(1, max(8, cap)+1):
        low, high, size = bounds(r, w, m)
        exact = low >= 0 and high < 32*m
        pair = all(ceil(m*p) == ceil(m*q) for _, _, _, _, p, q in events)
        assert not exact or pair
        if m == 8:
            v = [dot(x, r)+16*m-32*m*((dot(x, w)+4*m)//(8*m)) for x in X]
            assert (low, high) == (min(v), max(v))
            print(f"  mass=8 residues={size} extrema=[{low},{high}]")
        if m >= cap:
            assert not pair
        if pair and not exact:
            print(f"  mass={m} all segments agree but full response fails")
        if exact:
            valid.add(m)
    print(f"  all exact masses={sorted(valid)}")
    return valid


if __name__ == "__main__":
    result = []
    for j, (r, col, t) in enumerate(zip(R, B, T)):
        w = tuple(8*c+a-t for c, a in zip(col, A))
        result.append(check(r, w, j))
    print("joint", sorted(set.intersection(*result)))

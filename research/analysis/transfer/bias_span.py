"""Independent digit response bounds at the last unit of a radix-24 budget.

Only high weight places are occupied. Count exactly the admissible
upper-place strings for all signed masses at fixed absolute mass.
"""

from collections import Counter
from itertools import product

B = 24
P = 2**64 - 59
L, U = -32768, 32767
M = 2849
N = 14
A = U - L + 1 - (B-1)*M
G = (B**N-1)//(B-1)
MIN, MAX = (1+B)*L, (1+B)*U
assert A == 9


def count(x, n=N):
    """Number of n-place radix-24 integers with digits below A and value <= x."""
    if x < 0:
        return 0
    if x >= B**n:
        return A**n
    total = 0
    for i in reversed(range(n)):
        q, x = divmod(x, B**i)
        total += min(q, A)*A**i
        if q >= A:
            return total
    return total + 1


def ceilings(x, d):
    return -(-x//d)


def result(s):
    pos, neg = (M+s)//2, (M-s)//2
    low, high = -12*pos-11*neg, 11*pos+12*neg
    a, b = L-low, U-high
    assert a == (s-9)//2 and b == a+A-1
    start = ceilings(B**2*a*G + MIN, P)
    stop = (B**2*b*G + MAX)//P
    hits = 0
    for k in range(start, stop+1):
        lo = ceilings(k*P-MAX, B**2) - a*G
        hi = (k*P-MIN)//B**2 - a*G
        if hi >= lo:
            hits += count(hi) - count(lo-1)
    return hits, a, b, start, stop


def main():
    for n in range(1, 4):
        ok = {sum(d*B**i for i, d in enumerate(v)) for v in product(range(A), repeat=n)}
        q = 0
        for x in range(-1, B**n+1):
            q += x in ok
            assert count(x, n) == q
    rows = {s: result(s) for s in range(-M, M+1, 2)}
    hist = Counter(v[0] for v in rows.values())
    print(f"absolute_mass={M} signed_masses={len(rows)}")
    print(f"number of high strings -> signed masses {dict(sorted(hist.items()))}")
    assert sum(hist.values()) == M+1
    assert all(rows[s][0] for s in range(-7, 10, 2))
    for s in (1, 11, -11, min(rows, key=lambda k: (bool(rows[k][0]), abs(k))), M, -M):
        hits, a, b, start, stop = rows[s]
        print(f"S={s} Psum={(M+s)//2} Nsum={(M-s)//2} biases=[{a},{b}] "
              f"multiples=[{start},{stop}] high_strings={hits}")


if __name__ == "__main__":
    main()

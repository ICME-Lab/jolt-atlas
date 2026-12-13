"""Exact storage frontier for balanced systematic / parity strata and fixed address capacity."""

from itertools import product
from math import log2, prod

G = 2**64 - 2**32 + 1
p = 2**64 - 59
C = 2**18
R = C - 1
m = 1532920
emb = 5120
raw = 3076080
small = ((m - emb) * 13 + emb * 32) // 8
offset = 128 * sum(256**i for i in range(4))
assert offset == 2155905152 and offset + 127 * sum(256**i for i in range(4)) == 2**32 - 1
assert small * 8 == (m - emb) * 13 + emb * 32


def balanced(n, k):
    q, r = divmod(n, k)
    return q ** (k - r) * (q + 1) ** r


def ratio(C, s, t, P):
    R = C - 1
    # First fill every small parity bucket if its cap is below the water level.
    if P * (s + t) < R * t:
        return balanced(R - P, s), balanced(C, s)
    return balanced(R, s + t), balanced(C, s) * balanced(P, t)


# Exhaust the integer root assignment on small examples, including clipped optima.
for c in range(3, 14):
    for s, t, P in product(range(1, 4), range(1, 4), range(3, 9)):
        if s > c or t > P:
            continue
        lengths = [(c + i) // s for i in range(s)] + [(P + i) // t for i in range(t)]
        dp = {0: 1}
        for l in lengths:
            dp = {r: max((dp.get(r - i, 0) * i for i in range(1, min(r, l) + 1)), default=0) for r in range(c)}
        x, y = ratio(c, s, t, P)
        assert dp[c - 1] * y == x * prod(lengths)
print("integer allocation checked for 594 small partitions")


def qualifies(n, target, e, s, t, P):
    x, y = ratio(C, s, t, P)
    v = p ** (2 * e)
    # Include one fresh random projection over the cubic Goldilocks field.
    return (24 << target) * ((x * v + y * (44 + n - 22) ** e) * G**3 + y * v) <= v * y * G**3


def optimize(n, target, e):
    A = 1 << (n - 21)
    cap = 3 * C
    best = None
    # Every used systematic bucket takes one 32-bit limb in fp64.
    # A parity bucket takes two. Padding to the next power is public zero.
    for t in range(1, A // 2):
        for s in range(A - 2 * t, 0, -1):
            if not qualifies(n, target, e, s, t, cap):
                continue
            lo = t - 1
            hi = cap
            while hi > lo + 1:
                mid = (lo + hi) // 2
                if qualifies(n, target, e, s, t, mid):
                    hi = mid
                else:
                    lo = mid
            assert qualifies(n, target, e, s, t, hi)
            if hi > t:
                assert not qualifies(n, target, e, s, t, hi - 1)
            v = (hi, s * small + t * 8 * m, s, t)
            if best is None or v < best:
                best = v
                cap = hi
    return best


for n in [28, 29, 30]:
    for b, e in [(100, 1), (120, 2)]:
        P, read, s, t = optimize(n, b, e)
        x, y = ratio(C, s, t, P)
        delta = (1024 if n <= 29 else 2048) * (C + P)
        print(
            f"n={n} target={b} reps={e} systematic={s} parity={t} address={s + 2 * t} extra={P} "
            f"probe_bits={log2(y) - log2(x):.6f} raw_bytes={C * raw + P * m * 8} compact_bytes={C * small + P * m * 8} "
            f"delta_at_most={delta} packed_read={read} plain_read={s * raw + t * m * 8} T_bytes={24 * 18 * 8 * (s + 2 * t)}",
            flush=True,
        )
print("fixed sizes before optimization, one systematic word per entry")
for k, P in [(64, 3 * C), (128, C), (256, C // 2)]:
    print(k, "raw disk", C * raw + P * m * 8, "13-bit disk", C * small + P * m * 8)
for k, N in [(64, 4 * C), (128, 2 * C), (256, 3 * C // 2)]:
    rs = balanced(R, k) / balanced(N, k)
    coef = 44 + int(log2(k))
    print(
        "original",
        k,
        "sampling",
        round(-log2(rs), 5),
        "fixed, any24, any24 twice",
        *(round(-log2(B * (rs + (coef / p**2) ** e)), 5) for B, e in [(1, 1), (24, 1), (24, 2)]),
    )
print("mask-independent systematic decoding checks")
for v in [-offset, -4096, -1, 0, 1, 4095, 2**32 - 1 - offset]:
    for x in [0, 1, 2047, 8191]:
        assert x * (v + offset) < p
        assert (x * (v + offset) - x * offset) % G == x * v % G

print("conditional added errors only, ignoring hash/PCS and upstream errors")
s, t, P = 142, 57, 147364
x, y = ratio(C, s, t, P)
assert p > m * 2047 * (2**32 - 1) and 2**64 - 59 == p
for b in (1, 24):
    for rep in (1, 2):
        eps = b * (x / y + (51 / p**2) ** rep + 1 / G**3)
        print(f"B={b} interactive repetitions={rep} bits={-log2(eps):.7f}")
    for logq in (0, 20, 32):
        # Charge each distinct, fully specified ideal query once. Ignore the
        # second bridge test and charge the worst *single* local bad event.
        err = b * 2**logq * max(x / y, 9 / p**2, 2 / p**2, 1 / G**3)
        print(f"B={b} ideal total fresh prefixes=2^{logq} one-check union bits={-log2(err):.7f}")
print("one padded column per plane, 256 planes, and a single 19-level Merkle tree of column deltas")
print(
    "model columns",
    C + P,
    "planes across codebook",
    C + 2 * P,
    "padded bytes processed once",
    (C + 2 * P) * 8 * 2**21,
    "RS two radix-2 transform butterfly count",
    m * C * 18,
)
print(
    "raw delta storage",
    (C + P) * 1024,
    "all padded tree node hashes",
    (2**20 - 1) * 32,
    "independent paths max",
    199 * 19 * 32,
    "delta payload for 199 columns",
    199 * 1024,
)

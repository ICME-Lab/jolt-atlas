"""I0681. Full integer bias and a fresh dyadic column at each mass."""
from itertools import product
from math import prod
from dyadic_rows import R, X, dot
from dyadic_masses import bounds


def ceil(n, d):
    return -((-n)//d)


def edges(r):
    c = [a//32 for a in r]
    for i, j in product(range(len(r)), repeat=2):
        if c[i] < c[j]:
            span = r[j]-r[i]
            cuts = [(k, 32*k-r[i]) for k in range(c[i]+1, c[j]+1)]
            yield i, j, span, cuts


def limit(r, g):
    # Even an arbitrary bias cancels between the first and last cuts.
    limits = []
    for i, j, d, cuts in edges(r):
        n = len(cuts)
        if n >= 2 and g*d % 32:
            cap = max(ceil(2*d*v, (n-1)*abs(g*d-32*v))
                      for v in range((n-1)*g+1, (n+1)*g))
            limits.append((cap, i, j))
    if limits:
        return min(limits), False
    # A common residue h makes every m feasible with s=floor(m*h/32).
    # With s fixed to zero, use the largest single cut error of each pair.
    assert len({g*v % 32 for v in r}) == 1
    for i, j, d, cuts in edges(r):
        if len(cuts) < 2:
            continue
        caps = []
        for u, w in product(*(range(g*(v//32), g*(v//32)+g) for v in (r[i], r[j]))):
            v = w-u
            delta = max(abs(d*(g*k-u)-a*v) for k, a in cuts)
            caps.append(ceil(d*v, delta))
        limits.append((max(caps), i, j))
    return min(limits), True


def domains(r, g, m, choices):
    # Restrict one common remainder of the integer bias to [0,m).
    # Keep all corner-compatible symbols, including shifts of the column.
    pairs = []
    for i, j, d, cuts in edges(r):
        checks = [(g*m*k, ceil(m*a, d)) for k, a in cuts]
        passing = {}
        for u, w in product(choices[i], choices[j]):
            v, lo, hi = w-u, 0, m-1
            for target, first in checks:
                t = target-m*u-v*first
                lo, hi = max(lo, t), min(hi, t+v-1)
                if lo > hi:
                    break
            if lo <= hi:
                passing[u, w] = lo, hi
        if not passing:
            return []
        pairs.append((i, j, passing))
    pairs.sort(key=lambda p: len(p[-1]))
    pools = list(map(set, choices))
    for i, j, ok in pairs:
        pools[i].intersection_update(u for u, _ in ok)
        pools[j].intersection_update(w for _, w in ok)
    cases = []
    for a in product(*pools):
        lo, hi = 0, m-1
        for i, j, ok in pairs:
            l, h = ok.get((a[i], a[j]), (1, 0))
            lo, hi = max(lo, l), min(hi, h)
            if lo > hi:
                break
        if lo <= hi:
            cases.append((a, lo, hi))
    return cases


def assess(r, g, m, cases):
    # Complete the other supports. A constant target on a face follows
    # by taking convex combinations of its corner numerators.
    candidates = cases
    for i in range(m+1):
        for j in range(m+1-i):
            for k in range(m+1-i-j):
                if not candidates:
                    return {}
                x = (i, j, k, m-i-j-k)
                if x.count(0) >= 2:
                    continue
                base = m*g*(dot(r, x)//(32*m))
                out = []
                for a, low, high in candidates:
                    t = base-dot(a, x)
                    l, h = max(low, t), min(high, t+g*m-1)
                    if l <= h:
                        out.append((a, l, h))
                candidates = out
    return {a: (l, h) for a, l, h in candidates}


def spread(r, a, g):
    vals = [v-(32//g)*w for v, w in zip(r, a)]
    return max(vals)-min(vals)


def key(a, g):
    return tuple((v-a[0]) % g for v in a[1:])


def solve(raw, g):
    r = tuple(i+16 for i in raw)
    choices = [range(g*(v//32), g*(v//32)+g) for v in r]
    step = 32//g
    opt = min(max((v-h) % step for v in r) for h in range(step))
    cap, every = limit(r, g)
    found, fixed, pair = {}, {}, []
    for m in range(1, cap[0]+1):
        cases = domains(r, g, m, choices)
        if every:
            # Only the first nine masses can occur jointly (checked below).
            h = g*r[0] % 32
            a = tuple(g*v//32 for v in r)
            assert any(w == a and lo <= m*h//32 <= hi for w, lo, hi in cases)
            if m > 9:
                cases = [(w, 0, 0) for w, lo, hi in cases if lo == 0]
        if not cases:
            continue
        pair.append(m)
        assert m < cap[0]
        all_rows = assess(r, g, m, cases)
        if all_rows:
            found[m] = all_rows
            fixed[m] = {a: (0, 0) for a, (l, _) in all_rows.items() if l == 0}
            if not fixed[m]:
                del fixed[m]
        if m == 8:
            brute = {}
            for a in product(*choices):
                lo, hi = 0, m-1
                for x in X:
                    t = m*g*(dot(x, r)//(32*m))-dot(x, a)
                    lo, hi = max(lo, t), min(hi, t+m*g-1)
                    if lo > hi:
                        break
                if lo <= hi:
                    brute[a] = lo, hi
                if g == 8 and a in all_rows:
                    low, high, _ = bounds(raw, tuple(w-4 for w in a), m)
                    assert (low >= 0 and high < 32*m) == (all_rows[a][0] == 0)
            assert brute == all_rows
    if every:
        assert set(range(1, 10)) <= found.keys()
    free = 'all' if every else list(found)
    print(f'  cutoff={cap} fixed-only-bound={every} free={free} fixed={list(fixed)}')
    if not every:
        print(f'    pair-only-count={len(set(pair)-found.keys())} last-pair={max(pair)}')
    print(f'    min-width={opt}', end='')
    for S in (found, fixed):
        good = S.get(8, set())
        best = min((spread(r, a, g) for a in good), default=None)
        print(f' M8-count={len(good)} exact-width={best}', end='')
    print()
    return (found, fixed), every


def together(g, sets):
    all_m = set.intersection(*map(set, sets))
    shared, identical, low = {}, {}, {}
    for m in sorted(all_m):
        diff = set.intersection(*({key(a, g) for a in S[m]} for S in sets))
        same = set.intersection(*({tuple(v % g for v in a) for a in S[m]} for S in sets))
        common = set.intersection(*({(key(a, g), (m*a[0]+s) % g)
                                     for a, (l, h) in S[m].items()
                                     for s in range(l, min(h+1, l+g))} for S in sets))
        if diff:
            shared[m] = len(diff)
        if common:
            low[m] = len(common)
        assert all(d in diff for d, _ in common)
        if m % g == 0 and all(h == 0 for S in sets for _, h in S[m].values()):
            assert len(diff) == len(common)
        if same:
            identical[m] = len(same)
    print(f'  joint={sorted(all_m)} shared-differences={shared} identical-residues={identical}')
    print(f'    one-low-word={low}')
    if 8 in all_m:
        from collections import Counter
        count = [Counter(key(a, g) for a in S[8]) for S in sets]
        exact = prod(len(S[8]) for S in sets)
        aligned = sum(prod(c[d] for c in count) for d in count[0])
        print(f'    M8 exact={exact} aligned={aligned}')
        if aligned:
            for d in sorted(set.intersection(*(set(c) for c in count))):
                print('    M8', [[(w, bounds) for w, bounds in S[8].items() if key(w, g) == d]
                                 for S in sets])


if __name__ == '__main__':
    for g in [1, 2, 4, 8, 16]:
        print(f'g={g}')
        result = [solve(raw, g) for raw in R]
        for s, every in result:
            if every:
                assert any(not all_m and max(other[0]) <= 9 for other, all_m in result)
        for groups in zip(*(s for s, _ in result)):
            together(g, groups)

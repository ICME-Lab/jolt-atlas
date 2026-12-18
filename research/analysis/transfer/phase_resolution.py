"""I0683. Exact comparison for every positive mass and grid denominator."""

from fractions import Fraction as Q
from itertools import product, combinations
from math import ceil, gcd
from dyadic_rows import R, dot
from dyadic_family import assess, domains, key

C = [tuple((a+16)//32 for a in r) for r in R]
PAIRS = list(combinations(range(4), 2))
MASKS = list(product((0, 1), repeat=4))


def primitive(xs):
    q = gcd(*xs)
    return tuple(x//q for x in xs) if q > 1 else tuple(xs)


def closed(rows, dim):
    # Last column is the constant. All forms must be nonnegative.
    z = (0,)*dim+(1,)
    for i, r in enumerate(rows):
        if dot(z, r) >= 0:
            continue
        p = next((j for j in range(dim) if r[j]), None)
        if p is None:
            return None, {i: 1}
        # A successful extension has a point on the new boundary.
        s, a = (1 if r[p] > 0 else -1), abs(r[p])
        reduced = [tuple(a*x-s*t[p]*y for j, (x, y) in enumerate(zip(t, r)) if j != p)
                   for t in rows[:i]]
        y, fail = closed(reduced, dim-1)
        if fail:
            extra = -s*sum(k*rows[j][p] for j, k in fail.items())
            assert extra >= 0
            out = {j: k*a for j, k in fail.items()}
            if extra:
                out[i] = extra
            return None, out
        val = -s*dot(y, r[:p]+r[p+1:])
        z = primitive(tuple(a*t for t in y[:p])+(val,)+tuple(a*t for t in y[p:]))
    return z, None


def strict(forms):
    # Use an active subset. Solve h(z,t)>=1 including t>=1.
    forms = sorted(set(forms))
    unit = (0,)*(len(forms[0])-1)+(1,)
    active = [unit]
    while True:
        z, fail = closed([r+(-1,) for r in active], len(unit))
        if fail:
            cert = [(active[i], k) for i, k in fail.items()]
            # Independent check of the nonnegative cancellation on original forms.
            vals = [sum(k*r[i] for r, k in cert) for i in range(len(unit))]
            assert all(k > 0 and (r in forms or r == unit) for r, k in cert)
            assert not any(vals) and any(r != unit for r, _ in cert)
            return None, len(cert)
        z = z[:-1]
        assert z[-1] > 0 and all(dot(z, r) > 0 for r in active)
        bad = min(forms, key=lambda r: dot(z, r))
        if dot(z, bad) > 0:
            return z, 0
        active.append(bad)


def limit():
    # Compare oriented slopes in two columns on the same feature edge.
    limits = []
    for i, j in PAIRS:
        for a, b in combinations(range(3), 2):
            d, e = (R[k][j]-R[k][i] for k in (a, b))
            n, p = (abs(C[k][j]-C[k][i]) for k in (a, b))
            dist = min((d-e) % 32, (e-d) % 32)
            if n >= 2 and p >= 2 and dist:
                error = Q(2*abs(d)*(n+1), n-1)+Q(2*abs(e)*(p+1), p-1)
                limits.append((ceil(error/dist), i, j, a, b))
    return min(limits)


def slope(m, i, j, r, c):
    # Exact necessary slope bounds from all two-point reads.
    y = [((m-k)*r[i]+k*r[j]+16*m)//(32*m) for k in range(m+1)]
    ends = sorted({0, m} | {u for k in range(m) if y[k] != y[k+1] for u in (k, k+1)})
    step = c[j]-c[i]
    low, high = Q(-1), Q(1)
    for k, l in combinations(ends, 2):
        low = max(low, Q(m*(y[l]-y[k]-1), l-k)-step)
        high = min(high, Q(m*(y[l]-y[k]+1), l-k)-step)
    assert low < high
    return low, high


def surviving(m):
    masks = list(product(MASKS, repeat=2))
    for i, j in PAIRS:
        (l, h), (a, b), (c, d) = [slope(m, i, j, r, col) for r, col in zip(R, C)]
        ok = {(u, v) for u, v in product((-1, 0, 1), repeat=2)
              if max(l, a+u, c+v) < min(h, b+u, d+v)}
        masks = [(w, z) for w, z in masks if (w[j]-w[i], z[j]-z[i]) in ok]
        if not masks:
            break
    return masks


def simplex(m):
    for i in range(m+1):
        for j in range(m-i+1):
            for k in range(m-i-j+1):
                yield (i, j, k, m-i-j-k)


def columns(masks):
    return [tuple(c-u for c, u in zip(col, mask))
            for col, mask in zip(C, [(0,)*4, *masks])]


def cells(m, x, cols):
    return tuple(m*((dot(x, r)+16*m)//(32*m))-dot(x, b) for r, b in zip(R, cols))


def windows(m, cols):
    # Necessary pointwise intersection, with bounds on t1, t2, t2-t1.
    low, high = [-1, -1, -m], [m]*3
    for x in simplex(m):
        a, b, c = cells(m, x, cols)
        for i, v in enumerate((b-a, c-a, c-b)):
            low[i], high[i] = max(low[i], v-m), min(high[i], v+m)
            if low[i] >= high[i]:
                return None
        p, q = max(0, low[0]), max(0, low[1])
        if p >= high[0] or q >= high[1]:
            return None
        if max(low[2], q-high[0]) >= min(high[2], high[1]-p):
            return None
    return low, high


def forms(m, cols, fixed):
    if fixed is None:
        for unit in ((1, 0), (0, 1)):
            yield (0,)*4+unit+(0,)
            yield (0,)*4+tuple(-a for a in unit)+(m,)
    for x in simplex(m):
        for j, l in enumerate(cells(m, x, cols)):
            if fixed is None:
                a = x+(int(j == 1), int(j == 2))
            else:
                a = x
                l -= fixed[j]
            yield a+(-l,)
            yield tuple(-v for v in a)+(l+m,)


def witness(m, cols, fixed, z):
    # Check an actual integer solution at a power of two without using
    # the cell inequalities or any rational decisions from the search.
    g = 1
    while True:
        params = [ceil(Q(g*a, z[-1])) for a in z[:-1]]
        w = [tuple(g*v+u for v, u in zip(col, params[:4])) for col in cols]
        s = [0, *params[4:]] if fixed is None else [g*t for t in fixed]
        if all(all((dot(x, v)+b)//(g*m) == (dot(x, r)+16*m)//(32*m)
                   for r, v, b in zip(R, w, s)) for x in simplex(m)):
            if fixed is not None:
                assert all(k % g == 0 for k in s)
            return g, params[:4], s, cols
        g *= 2


def solve(m):
    masks = surviving(m)
    if not masks:
        return False, False
    count = 0
    largest = 0
    free = common = None
    tries = 0
    for masks_j in masks:
        cols = columns(masks_j)
        region = windows(m, cols)
        if region is None:
            continue
        count += 1
        z, fail = strict(forms(m, cols, None))
        largest = max(largest, fail)
        if z is None:
            continue
        if free is None:
            free = witness(m, cols, None, z)
        l, h = region
        for p in range(l[0]+1, h[0]):
            for q in range(max(l[1], p+l[2])+1, min(h[1], p+h[2])):
                tries += 1
                fixed = (0, p, q)
                y, fail = strict(forms(m, cols, fixed))
                largest = max(largest, fail)
                if y:
                    common = witness(m, cols, fixed, y)
                    break
            if common:
                break
        if common:
            break
    print(f'M={m} masks={len(masks)} visited-pointwise={count} fixed-tries={tries} '
          f'certificate-max={largest} free={free} low={common}')
    return bool(free), bool(common)


def checks():
    # M=5. The only integer shifts left after pointwise and slope tests
    # fail at a midpoint. Check them even on patterns failing the LP.
    tested = []
    for masks in surviving(5):
        cols = columns(masks)
        for p, q in product(range(5), repeat=2):
            intervals = {}
            for x in simplex(5):
                L = [v-t for v, t in zip(cells(5, x, cols), (0, p, q))]
                intervals[x] = max(L), min(L)+5
                if max(L) >= min(L)+5:
                    break
            else:
                l, m, h = [intervals[0, k, 0, 5-k] for k in (2, 3, 4)]
                assert l[0]+h[0] >= 2*m[1]
                tested.append((p, q, masks, l, m, h))
    assert len(tested) == 1
    print('M5 midpoint', tested[0])

    # M=9. Same change in inputs, incompatible phase differences.
    pairs = surviving(9)
    assert len(pairs) == 2
    x, y = (8, 1, 0, 0), (1, 3, 3, 2)
    u, v = (9, 0, 0, 0), (2, 2, 3, 2)
    assert all(a-b == c-d for a, b, c, d in zip(x, y, u, v))
    for masks in pairs:
        cols = columns(masks)
        low = cells(9, x, cols)[0]-cells(9, y, cols)[0]
        high = cells(9, u, cols)[1]-cells(9, v, cols)[1]
        assert (low, high) == (-13, 5)
        print('M9 equal change', masks, low, high)


def fine(m, g):
    possible = []
    for col in R:
        r = tuple(a+16 for a in col)
        choices = [range(g*(v//32), g*(v//32)+g) for v in r]
        cand = assess(r, g, m, domains(r, g, m, choices))
        ok = {(key(a, g), (m*a[0]+s) % g): (a, s) for a, (l, h) in cand.items()
              for s in range(l, h+1)}
        possible.append(ok)
    joint = set.intersection(*map(set, possible))
    if joint:
        k = min(joint)
        picked = [a[k] for a in possible]
        for x in simplex(m):
            result = [dot(x, w)+s for w, s in picked]
            assert len({z % g for z in result}) == 1
            assert all(z//(g*m) == (dot(x, col)+16*m)//(32*m) for z, col in zip(result, R))
        return len(joint), picked


if __name__ == '__main__':
    cutoff = limit()
    print('cutoff, inputs, columns (zero based)', cutoff)
    cases = {m: solve(m) for m in range(1, cutoff[0])}
    print('shared differences', [m for m, (p, q) in cases.items() if p])
    print('common lower remainder', [m for m, (p, q) in cases.items() if q])
    checks()
    # Independent enumeration at fixed denominator using O0364.
    for g in range(1, 33):
        success = fine(6, g)
        if success:
            print('M6', g, success)

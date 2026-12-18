"""Exact finite counterexample. All weights and sums use integer numerators."""

from itertools import product
from struct import pack


# Columns in units of 1/128 and proposed stored codes.
R = ((-140, 108, -121, -125), (83, -123, -129, -131), (-7, 80, -123, -124))
B = ((-4, 3, -4, -4), (3, -4, -4, -4), (0, 2, -4, -4))
A = (-3, 3, 1, 0)
T = (0, 1, -1)
X = [(i, j, k, 8-i-j-k) for i in range(9) for j in range(9-i) for k in range(9-i-j)]
assert len(X) == 165
assert all(pack(">f", r / 128)[2:] == b"\x00\x00" for col in R for r in col)
assert all(-4 <= b <= 3 for col in B for b in col)


def dot(x, w):
    return sum(i*j for i, j in zip(x, w))


def outputs(w, d=64):
    return [(dot(x, w) + d//2) // d for x in X]


def bias_range(w, y, d):
    v = [d*r - dot(x, w) for x, r in zip(X, y)]
    return max(v), min(v)+d-1


def contrasts(w):
    return tuple(x-w[0] for x in w[1:])


def share(w):
    return tuple(c % 8 for c in contrasts(w))


def codes(r, e):
    return range(-((e-r)//4), (e+r)//4+1)


def verify():
    matrices = []
    passing = []
    misses = set()
    for j, (ref, grid, t) in enumerate(zip(R, B, T)):
        w = tuple(8*b+a-t for b, a in zip(grid, A))
        nearest = tuple((r+2)//4 for r in ref)
        y = outputs(ref, 256)
        assert len(set(y)) > 1 and y == outputs(w)
        assert set(product(*(codes(r, 2) for r in ref))) == {nearest}
        assert max(abs(r-4*z) for r, z in zip(ref, w)) == 3
        assert max(abs(r-4*z) for r, z in zip(ref, nearest)) == 1
        wrong = {x for x, u, v in zip(X, y, outputs(nearest)) if u != v}
        misses.update(wrong)
        lo, hi = bias_range(nearest, y, 64)
        assert lo > hi
        # Any exact denominator-64 grid with step eight and any offset
        # must translate to the same corner answers and a phase in [0,8).
        corners = [(v+16)//32 for v in ref]
        left, right = bias_range(corners, y, 8)
        assert left > right
        pairs = {}
        for x, v in zip(X, y):
            k = dot(x, corners)
            if k in pairs and pairs[k][1] != v:
                break
            pairs[k] = x, v
        else:
            raise AssertionError("no equal-score obstruction")
        print(f"column={j} missed={len(wrong)} bias=[{lo},{hi}] coarse=[{left},{right}] "
              f"corner-score={k} rows={pairs[k][0]},{x} outputs={pairs[k][1]},{v}")
        # Check the signed shared division and residue-sensitive error
        # certificate for every row, including negative ties.
        flat_bad = False
        e = [r-4*z for r, z in zip(ref, w)]
        low, high = 8*min(e), 8*max(e)
        for x, v in zip(X, y):
            c, s = divmod(dot(x, A)+32, 8)
            q, h = divmod(c+dot(x, grid)-t, 8)
            r = (dot(x, w)+32) % 64
            assert q == v and r == 8*h+s
            assert 0 <= 4*r+dot(x, e) < 256
            flat_bad |= 4*r+low < 0 or 4*r+high >= 256
        assert flat_bad
        choices = list(product(*(codes(v, 3) for v in ref)))
        assert w in choices
        matrices.append(choices)
        passing.append({c for c in choices if outputs(c) == y})
    counts = [0, 0, 0, 0]
    for cols in product(*matrices):
        aligned = len(set(map(share, cols))) == 1
        exact = all(c in ok for c, ok in zip(cols, passing))
        counts[0] += 1
        counts[1] += aligned
        counts[2] += exact
        counts[3] += aligned and exact
        if aligned:
            # One rectangle forces width seven even with free offsets.
            assert abs(contrasts(cols[0])[0]-contrasts(cols[1])[0]) == 8*14
    print(f"rows={len(X)} distinct-rows-missed={len(misses)} "
          f"within-boxes={counts[0]} aligned={counts[1]} exact={counts[2]} both={counts[3]}")


if __name__ == "__main__":
    verify()

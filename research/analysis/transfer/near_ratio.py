"""O0368. Complete signed endpoint checks and synthetic row accounting."""
from collections import Counter
from math import gcd, isqrt
from random import Random
from shift_cell import A, H, K, M, nearest, solve


def sign(v):
    return (v > 0) - (v < 0)


def choices(a, E, h):
    if a % 2:
        return (0,), 0, a-1
    if E == 0:
        return (0, -1), -1, a-1
    s = sign(E)*sign(h)
    if h == 0 and E > 0:
        return (0, 1, -1), 0, a
    return (0, s), s, a - (E < 0)


def first(N, D, peak):
    m = 2*peak+1
    for b in range(1, m+1):
        a = nearest(b*N, D)
        E = b*N-a*D
        if a > 0 and m*abs(E) < D:
            assert gcd(a, b) == 1
            return a, b, E
    raise AssertionError((N, D, peak))


def small():
    stat = Counter()
    for r in range(1, 5):
        for D in range(1, 18):
            for N in range(1, 8*D+1):
                for b in range(1, 2*r+2):
                    a = nearest(b*N, D)
                    E = b*N-a*D
                    if not a or (2*r+1)*abs(E) >= D:
                        continue
                    for h in range(-r, r+1):
                        stat["cells"] += 1
                        marks, s, rad = choices(a, E, h)
                        for x in range(-38, 39):
                            v = b*x-a*h
                            ref = nearest(D*x, N) == h
                            joint = any(abs(2*(v-e)) < a for e in marks)
                            wide = abs(2*v-s) <= rad
                            assert ref == joint == wide
                            stat["positions"] += 1
                            stat["matches"] += ref
                            if 2*abs(v) == a:
                                stat["short tie", sign(E), ref] += 1
    print("grid", dict(stat))
    # h=-1, |h|=1, N/D=4/3 and a/b=1. Strictness is needed.
    assert 3*abs(4-3) == 3 and nearest(-2*3, 4) == -1
    assert all(abs(2*(-2+1-e)) >= 1 for e in choices(1, 1, -1)[0])


def samples():
    rng = Random(4879)
    for _ in range(512):
        xs = [rng.randint(-10**12, 10**12) for _ in range(1024)]
        scale = isqrt(sum(x*x for x in xs))
        yield [nearest(x*H*760000000, scale) for x in xs]


def controls():
    c = 2*K*11600
    for name, pair in [
        ("all ties", (c*256-c//2, -c*256-c//2)),
        ("strict first", (c*256+c//2-1, c*256-c//2+1)),
        ("strict second", (c*257-c//2+255, c*255+c//2-257)),
    ]:
        yield name, pair*512
    for direction in (1, -1):
        lead = [c*t for t in (8191, 127, 15, 5, 2)]
        lead[-2] += direction
        lead[-1] -= 2*direction
        yield f"perturb {direction:+}", lead+[(-1)**i*(c//2) for i in range(1019)]
    yield "unit", [1]+[0]*1023
    yield "axis", [-2**44]+[0]*1023
    yield "flat", [-2**44]*1024
    yield "shell", [511, 513]*512


def bits(width):
    return (width-1).bit_length()


def check(row, hs, N, D, peak):
    a, b, E = first(N, D, peak)
    S, P = D-A, N//2
    assert N%2 == 0 and 0 < P <= 2**44*262656 and abs(S-A) <= 262656
    assert (P-sum(x*h for x, h in zip(row, hs)))%M == 0
    assert (S-sum(h*h for h in hs))%M == 0
    assert a <= (2*peak+1)*2**36 and abs(E)*(2*peak+1) < D
    short = true = shifted = 0
    for x, h in zip(row, hs):
        assert abs(x) <= 2**44 and abs(h) <= peak and h == nearest(D*x, N)
        v = b*x-a*h
        assert abs(v) <= 4783503189396986571
        marks, s, rad = choices(a, E, h)
        e = next(t for t in marks if 2*abs(v-t) < a)
        u, w = v-e, 2*v-s
        assert abs(w) <= rad and (v-u-e)%M == (2*v-w-s)%M == 0
        short += 2*abs(v) == a
        true += 2*abs(D*x-N*h) == N
        shifted += e != 0
    assert short == shifted
    narrow = 2*((a-1)//2)+1
    wide = 2*rad+1
    return dict(a=a, b=b, E=E, hcap=peak, short=short, exact=true,
                joint=bits(4*peak+3)+bits(narrow),
                signed=bits(2*peak+1)+bits(wide),
                core=bits(narrow), doubled=bits(wide))


def rows():
    sums = {"fixed": [], "bucket": []}
    for xs in samples():
        hs, N, D = solve(xs)
        bucket = (1 << max(map(abs, hs)).bit_length())-1
        for label, cap in (("fixed", H), ("bucket", min(bucket, H))):
            sums[label].append(check(xs, hs, N, D, cap))
    for label, data in sums.items():
        print(label, "rows", len(data))
        for v in ("b", "core", "doubled", "joint", "signed"):
            a = sorted(z[v] for z in data)
            print(v, "min lower-median max sum", a[0], a[255], a[-1], sum(a))
        for v in ("hcap", "short", "exact", "core"):
            print(v, sorted(Counter(z[v] for z in data).items()))
        print("mode", sorted(Counter((z["a"]%2, sign(z["E"])) for z in data).items()))
    for name, xs in controls():
        print(name, check(xs, *solve(xs), H))


if __name__ == "__main__":
    small()
    rows()

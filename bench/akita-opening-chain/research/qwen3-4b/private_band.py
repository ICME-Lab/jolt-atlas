"""Replay the v32 public directions before replacing regular records by a row sumcheck."""
import csv
import struct
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
VOLUME = Path(sys.argv[2])
B, M, H = 1 << 16, 1 << 24, 2560
E = H * 4295 << 48
P = 2**64 - 59
ROWS = 73 * 1024


def first(k):
    m = 1 << k
    return (m * (B // 2) - B + m - 2) // (m - 1) + 1


def cut(t, upper):
    h, v = divmod(E // M, t)
    l, r = divmod(M * v - 1, t)
    if upper:
        l, r = l + 1, t - 1 - r
    assert 0 <= h <= 21990400 and 0 <= l <= M and 0 <= v < t and 0 <= r < t
    assert t * h + v == E // M and t * h < P
    assert t * l < P and M * v < P
    if upper:
        assert t * l == M * v + r
    else:
        assert t * l + r + 1 == M * v
    assert M * h + l == (E - 1) // t + int(upper)
    return M * h + l


def coverage():
    with (OUT / 'bands.csv').open('w') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow('band first regular first_a last_d max_h max_Q_bound max_width_bound'.split())
        for k in range(8, 21):
            step = (1 << k) - 1
            maxQ = maxWidth = 0
            for c in range(first(k) + 1, B + 1):
                d = B + step * c
                a = d - step
                assert 2**23 < a < d <= 2**36 and 32000 * step <= d
                u, g = cut(d, True), cut(a, False)
                for cap, R in [(2686977279, H << 20), (168428799, H << 16)]:
                    delta = step * (R + cap) + g
                    maxQ = max(maxQ, cap - R + 2624000 + delta // d)
                    maxWidth = max(maxWidth, delta - u)
                    assert d * (R - cap) < P and d * (65535 * 1025) < P // 2
                    assert -d * u + E <= 0 < d * (1 - u) + E
                    assert -a * (g + 1) + E <= 0 < -a * g + E
            assert maxQ < 2**26 and maxWidth < 2**60
            t = B + step * first(k)
            w.writerow([k, first(k), B - first(k), t, d, E // M // t, maxQ, maxWidth])


def read(run, name, path):
    data = path.read_bytes()
    assert data[:8] in (b'Q4Head01', b'Q4Head32')
    regular = edits = banks = start = jumps = other = nj = 0
    maxQ = maxV = maxW = 0
    for u in range(ROWS):
        k, c, n, r, j, e1, e2, n_j = struct.unpack_from('<BIIqqhhB', data, 268 + 30 * u)
        nj += n_j
        edits += bool(e1) + bool(e2)
        if k > 20:
            banks += 1
        elif k < 8:
            other += 1
        elif c == first(k):
            start += 1
        elif n_j:
            jumps += 1
        else:
            regular += 1
            R, cap = (H << 16, 168428799) if u // 1024 % 2 else (H << 20, 2686977279)
            m, d = 1 << k, B + ((1 << k) - 1) * c
            a = d - m + 1
            assert first(k) < c <= B and not j
            assert (d - c) // 2 + c // 2 == d // 2
            Q = cap - n
            v = d * (R - n) - cut(d, True) - 2 * r
            w = (2 * d - a) * n + 2 * r - a * R + cut(a, False)
            assert 0 <= Q < 2**26 and 0 <= min(v, w) <= max(v, w) < 2**60
            assert v + w == (m - 1) * (R + n) + cut(a, False) - cut(d, True)
            assert abs(r) <= 1312000 * d
            maxQ, maxV, maxW = max(maxQ, Q), max(maxV, v), max(maxW, w)
    outside = ROWS - regular
    assert outside == banks + start + jumps + other
    return [run, name, regular, banks, start, jumps, other, edits, nj, maxQ, maxV, maxW]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    coverage()
    cases = [(93, 'history', 'packed-0'), (93, 'space', 'packed-1'), (93, 'sum', 'short-0'),
             (92, 'tail', 'serial-2'), (92, 'early', 'early-0'), (92, 'sample', 'policy-0'),
             (92, 'samplelong', 'top-0')]
    with (OUT / 'histories.csv').open('w') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow('run input regular bank first jump low edits jump_slots max_Q max_V max_W'.split())
        for run, name, key in cases:
            path = VOLUME / (VOLUME / f'v{run}').read_text().strip() / 'results' / f'{key}.bin'
            w.writerow(read(run, name, path))


if __name__ == '__main__':
    main()

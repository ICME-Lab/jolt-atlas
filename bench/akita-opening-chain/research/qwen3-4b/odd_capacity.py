"""Reconstruct exact endpoint witnesses from the released integer table."""
from collections import Counter
from hashlib import sha256
from itertools import combinations_with_replacement, product
from math import exp, floor, sqrt
from pathlib import Path
import json
import struct
import sys


def select(row, m):
    # Stable priority. Use positive current masses before the zero boundary.
    left = 2 * (m - sum(e for e, _ in row)) + 1
    assert 0 < left < 2 * sum(f - e for e, f in row)
    w = [2 * e for e, _ in row]
    for i in sorted(range(len(row)), key=lambda i: row[i][0] == 0):
        e, f = row[i]
        step = min(2 * (f - e), left)
        w[i] += step
        left -= step
    assert not left and sum(w) == 2 * m + 1
    assert sum(x % 2 for x in w) == 1
    assert all(2 * e <= x <= 2 * f and (x % 2 or x in (2 * e, 2 * f))
               for x, (e, f) in zip(w, row))
    minimum = sum(e > 0 for e, _ in row) + max(0, m + 1 - sum(f for e, f in row if e))
    assert sum(x > 0 for x in w) == minimum <= m + 1
    return w


def small():
    alphabet = [(e, f) for e in range(5) for f in range(e, 5) if e or f <= 1]
    checked = valid = 0
    for n in range(5):
        for row in combinations_with_replacement(alphabet, n):
            best = {}
            for w in product(*(range(2 * e, 2 * f + 1) for e, f in row)):
                best[sum(w)] = min(best.get(sum(w), n + 1), sum(x > 0 for x in w))
            for m in range(4 * n + 2):
                checked += 1
                ok = sum(e for e, _ in row) <= m < sum(f for _, f in row)
                assert ok == (2 * m + 1 in best)
                if ok:
                    valid += 1
                    assert sum(x > 0 for x in select(row, m)) == best[2 * m + 1]
    return dict(checked=checked, valid=valid)


def exact(values, m):
    edges = list(zip(values, [m + 1, *values[:-1]]))
    assert all(0 <= e <= f for e, f in edges) and not values[-1]
    assert max(f for e, f in edges if not e) == 1
    gaps = {p: i for i, p in enumerate(edges)}
    jumps = Counter(f - e for e, f in edges)
    choices = sum(1 + f - e + (f != e) for e, f in edges)
    assert choices == len(values) + m + 1 + len(values) - jumps[0]
    out = dict(sha256=sha256(struct.pack("<131072H", *values)).hexdigest(),
               labels=len(gaps), jumps=dict(sorted(jumps.items())), choices=choices,
               full=len(values) + 2 * (m + 1), cases={})
    for kind in ["runs", "chunks", "active"]:
        # The two price-x labels are a plateau and a drop of one.
        # Take the cheapest distinct identifiers, then put any remaining
        # mass on a fresh plateau at exponent zero.
        if kind == "active":
            row = [(0, 1)] * (m + 1)
        else:
            items = sorted((x << b, b, x, drop) for b in range(1 if kind == "runs" else 10)
                           for x in range(1, 512) for drop in [0, 1])
            take = []
            remain = m
            for cost, b, x, drop in items:
                if cost > remain:
                    break
                take.append((b, x, drop))
                remain -= cost
            assert remain < cost < 512
            if remain:
                at = max(i for i, (b, x, drop) in enumerate(take) if not b and not drop)
                _, x, _ = take[at]
                take[at] = (0, x + remain, 0)
            assert len(set(take)) == len(take)
            row = [(x - drop, x) for b, x, drop in take for _ in range(1 << b)]
            row.append((0, 1))
        assert sum(f for e, f in row) == m + 1
        w = select(row, m)
        counts = Counter((e, a) for (e, f), a in zip(row, w) if a)
        result = dict(active=sum(counts.values()), runs=len(counts),
                      chunks=sum(k.bit_count() for k in counts.values()))
        if kind != "active":
            assert result[kind] == len(take) + 1
        if m == 4096:
            assert result[kind] == dict(runs=128, chunks=174, active=4097)[kind]
        # Each row uses actual dictionary offsets. No hidden model states assumed.
        records = Counter((gaps[p], a) for p, a in zip(row, w))
        result["current"] = sum(e for e, _ in row)
        result["previous"] = sum(f for _, f in row)
        result["gap_w_count"] = [[g, a, records[g, a]] for g, a in sorted(records)]
        out["cases"][kind] = result
    return out


def main():
    reg = Path(sys.argv[1]).read_bytes()
    assert sha256(reg).hexdigest() == "7d186eb754fc37d88da405c70c0f9340747ab92f0e16c21c861bc5348563b153"
    result = {"small": small()}
    for m in [4096, 32768]:
        tau = 64 * sqrt(128) * (26 / 16) ** 2
        a = [floor(m * exp(-g / tau) + .5) for g in range(131072)]
        if m == 4096:
            assert struct.pack("<131072H", *a) == reg[287472:287472 + 262144]
        result[m] = exact(a, m)
        for name, case in result[m]["cases"].items():
            print(m, name, *(case[t] for t in ["active", "runs", "chunks", "current", "previous"]))
    print(result["small"])
    Path(sys.argv[2]).write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()

"""Count certified full-vocabulary row transfers. No time estimate.

Read final normalized rows from the public hints. Decode the original
gap digits for the off-line census. All selection and final decisions
use integer inequalities. No inexact nearest-neighbor result is trusted.
"""

import csv
import math
import struct
import sys
from pathlib import Path

import numpy as np

k, v, body = 1024, 151936, 28
root = Path(sys.argv[1])
outfile = Path(sys.argv[2])
weights = np.vstack(
    [np.memmap(root / "p1001" / f"w{i:02}.i16", mode="r", dtype="<i2", shape=(16384, k)) for i in range(28, 38)]
)[:v]
norm2 = np.concatenate([np.einsum("ij,ij->i", u, u, dtype=np.int64) for u in np.array_split(weights, 32)])
m = np.array([math.isqrt(int(w) - 1) + 1 if w else 0 for w in norm2])
assert ((m * m >= norm2) & ((m == 0) | ((m - 1) ** 2 < norm2))).all()
print("head row norms", m.min(), np.median(m), m.max(), flush=True)


def rows(path, ids, p, r):
    t = len(ids) - 1
    a = np.memmap(path / "hints", dtype="<i2", mode="r")
    initial = a[: t * k].reshape(t, k)
    assert np.array_equal(weights[ids[:-1]], initial)
    wins = a[-2 * r :].view("<i4").astype(np.int64)
    data = a[t * k : -2 * r]
    last = -3
    starts = []
    for j in np.flatnonzero(data == -32768):
        if j >= last + 3:
            last = j
            starts.append(j)
    starts = np.array(starts, dtype=np.int64)
    keep = np.ones(data.size, dtype=bool)
    keep[starts + 1] = False
    keep[starts + 2] = False
    decoded = data[keep]
    pos = starts - 2 * np.arange(len(starts))
    values = data[starts + 1].astype(np.uint16).astype(np.int64) + (data[starts + 2].astype(np.int64) << 16)
    assert ((values <= -32768) | (values >= 32768)).all()
    assert decoded.size == body * 6 * t * k
    # Only O and down are used in the residual stream.
    layer = decoded.reshape(body, 6, t, k)
    h = initial + layer[:, 4].sum(axis=0, dtype=np.int64) + layer[:, 5].sum(axis=0, dtype=np.int64)
    mask = pos // (t * k) % 6 >= 4
    np.add.at(h.ravel(), pos[mask] % (t * k), values[mask] + 32768)
    assert np.abs(h).max() < 1 << 23
    x = h[p - 1 :]
    gain = np.fromfile(path / "model", dtype="<i4", count=k, offset=body * 9216).astype(np.int64)
    rad = (x * x).sum(axis=1) * 4 + 4295
    rts = np.array([math.isqrt(int(z)) for z in rad], np.int64)
    inv = ((1 << 30) + rts // 2) // rts
    assert int(np.abs(x).max()) * int(np.abs(gain).max()) * int(inv.max()) < 2**62
    x = (x * inv[:, None] * gain + (1 << 23)) >> 24
    assert (np.sum(weights[ids[p:]] * x, axis=1) == wins).all()
    return x, wins


def tiles(path, t, r):
    base = body * 42 * t * k * 3 // 8
    n = r * 9 * k * 3 // 8
    for tile in range(149):
        a = np.fromfile(path / "input.bin", dtype=np.uint8, count=n, offset=base + tile * n)
        a = a.reshape(r, 9, k // 8, 3).astype(np.uint32)
        b = a[:, :, :, 0] + (a[:, :, :, 1] << 8) + (a[:, :, :, 2] << 16)
        result = np.zeros((r, k // 8, 8), np.uint32)
        for j in range(8):
            q = (b >> (3 * j)) & 7
            result[:, :, j] = np.sum(
                q << np.arange(0, 27, 3, dtype=np.uint32)[None, :, None], axis=1, dtype=np.uint32
            )
        w = min(k, v - tile * k)
        yield tile * k, result.reshape(r, k)[:, :w].astype(np.int64)


def dot(x, y):
    if int(abs(x).max()) * int(abs(y).max()) * k < 2**52:
        return (x.astype(np.float64) @ y.astype(np.float64).T).astype(np.int64)
    return x @ y.T


def work(path, emit):
    raw = (path / "request").read_bytes()
    p, r = struct.unpack("<II", raw[:8])
    ids = np.frombuffer(raw, dtype="<u4", offset=8).astype(np.int64)
    t = p + r - 1
    assert len(ids) == p + r
    labels = ids[p:]
    x, wins = rows(path, ids, p, r)
    s = np.unique(ids[:-1])
    in_s = np.zeros(v, bool)
    in_s[s] = True
    okay = in_s[labels]
    threshold = 1024 * ((wins + 512) // 1024) + 511
    limit = threshold - 1024
    known = dot(x, weights[s])
    assert np.all(known + 1024 * (s[None, :] < labels[:, None]) <= threshold[:, None])
    gram = dot(x, x)
    q = gram.diagonal()
    print(path.name, "public", len(s), "labels seen", okay.sum(), "max X", abs(x).max(), flush=True)
    # Bucket definitions and radii are independent of this request.
    widths = [0, 512, 128, 32, 8]
    tests = []
    for step in widths:
        rad = np.full_like(m, m.max()) if step == 0 else ((m + step - 1) // step) * step
        radii, inv = np.unique(rad, return_inverse=True)
        tests.append((step, radii, inv, np.full((r, len(radii)), -(2**60), np.int64)))
    short = np.zeros(10, np.int64)
    largest = 0
    for start, gap in tiles(path, t, r):
        cols = np.arange(start, start + gap.shape[1])
        scores = threshold[:, None] - 1024 * (cols[None, :] < labels[:, None]) - gap
        check = np.nonzero(in_s[cols])[0]
        if len(check):
            assert np.array_equal(scores[:, check], known[:, np.searchsorted(s, cols[check])])
        # Spot-check every score for the first, center and final rows.
        sample = np.array([0, r // 2, r - 1])
        assert np.array_equal(scores[sample], dot(x[sample], weights[cols]))
        span = gap.max(axis=1) - gap.min(axis=1)
        largest = max(largest, int(gap.max()))
        for i in range(10):
            short[i] += (span < (1 << (3 * i))).sum()
        remain = ~in_s[cols]
        for _, _, tag, upper in tests:
            local = tag[cols]
            for b in np.unique(local[remain]):
                z = scores[:, remain & (local == b)].max(axis=1)
                np.maximum(upper[:, b], z, out=upper[:, b])
    print("tile spread", short, "max", largest, flush=True)
    for step, radii, tag, upper in tests:
        # At most one certificate per included representative and group.
        live = upper[0] != -(2**60)
        radii2 = [int(z) ** 2 for z in radii[live]]
        u = upper[:, live].tolist()
        for scale in (1, 1024):
            fallback = anchors_used = checks = 0
            anchors = []
            saved = 0
            widest = 0
            sizes = []
            for i in range(r):
                if not okay[i]:
                    fallback += 1
                    continue
                for z in range(len(anchors) - 1, -1, -1):
                    checks += 1
                    j = anchors[z]
                    a, c, h = int(q[j]), int(gram[i, j]), int(q[i])
                    mult = 1 if scale == 1 else max(0, (scale * c + a // 2) // a) if a else 0
                    dist = scale * scale * h + mult * mult * a - 2 * scale * mult * c
                    assert dist >= 0
                    for b2, ub in zip(radii2, u[j]):
                        budget = scale * int(limit[i]) - mult * ub
                        if budget < 0 or budget * budget < b2 * dist:
                            break
                    else:
                        saved += 1
                        sizes[z] += 1
                        break
                else:
                    # Only inspect this row's maximum after no earlier
                    # representative has discharged its comparison.
                    if max(u[i]) > int(limit[i]):
                        fallback += 1
                        continue
                    anchors.append(i)
                    sizes.append(1)
            widest = max(sizes, default=0)
            anchors_used = len(anchors)
            assert fallback + anchors_used + saved == r
            cells = body * 42 * t + 9 * 149 * (r - saved)
            orig = body * 42 * t + 9 * 149 * r
            emit.writerow(
                [
                    t,
                    p,
                    r,
                    len(s),
                    int(okay.sum()),
                    largest,
                    int(short[7]),
                    int(short[8]),
                    step,
                    len(radii2),
                    scale,
                    fallback,
                    anchors_used,
                    saved,
                    widest,
                    checks,
                    (orig + 16383) // 16384,
                    (cells + 16383) // 16384,
                    saved * v * k,
                    r * len(s) * k,
                    checks * k,
                    anchors_used * len(radii2) * 4,
                ]
            )
            print(t, r, step, scale, anchors_used, saved, widest, fallback, flush=True)


if __name__ == "__main__":
    with outfile.open("w") as f:
        emit = csv.writer(f, lineterminator="\n")
        emit.writerow(
            "T P R public_ids seen_labels max_gap spans_21 spans_24 norm_step groups scale fallback anchors saved largest_group trials original_D reduced_D saved_head_products public_products pair_products upper_bytes".split()
        )
        for case in sys.argv[3:]:
            work(root / f"p{case}", emit)
            f.flush()

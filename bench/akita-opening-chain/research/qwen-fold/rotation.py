"""I0110. Encode exact QK witnesses without storing normalized quotients.
This experiment checks integer relations on two fixtures, not a new verifier.
"""

import csv
import hashlib
import math
import os
import sys
from pathlib import Path

import bridges
import numpy as np


def classes(c, s):
    p = np.gcd(np.gcd(c, s), 16)
    both = (c // p) & (s // p) & 1
    a = np.where(both, (c + s) // (2 * p), c // p)
    b = np.where(both, (s - c) // (2 * p), s // p)
    assert np.array_equal(c, p * (a - both * b)) and np.array_equal(s, p * (b + both * a))
    assert ((a * a + b * b) % 2 == 1).all() and (16 % (p * (1 + both)) == 0).all()
    return p, both


def exhaustive(model):
    c, s = np.frombuffer(model, "i1", 4096, 28 * 9216 + 4096).astype(np.int64).reshape(2, -1)
    matrices = set(zip(c.tolist(), s.tolist()))
    p, both = classes(c, s)
    pairs = np.arange(256)
    x, y = pairs // 16 - 8, pairs % 16 - 8
    accepted = 0
    for a, b in matrices:
        f, par = classes(np.array(a), np.array(b))
        direct = set(zip(((a * x - b * y + 8) % 16 - 8).tolist(), ((b * x + a * y + 8) % 16 - 8).tolist()))
        ok = (x % f == 0) & (y % f == 0) & ((par == 0) | (((x // f - y // f) % 2) == 0))
        assert set(zip(x[ok], y[ok])) == direct
        assert len(direct) == 256 // (f * f * (1 + par))
        accepted += len(direct)
    return {
        "matrices": len(matrices),
        "pairs_checked": len(matrices) * 256,
        "accepted": accepted,
        "unit": int(((p == 1) & (both == 0)).sum()),
        "same_parity": int(both.sum()),
        "even2": int((p == 2).sum()),
        "even4": int((p == 4).sum()),
        "fixed": int((p == 16).sum()),
    }


def width(cap):
    # Use only full octal cells for the signed value. The original
    # 24-bit interval already excludes +2^23 even if the bound includes it.
    assert cap.min() >= 0 and cap.max() <= 2**23
    return np.searchsorted([0, 3, 31, 255, 2047, 16383, 131071, 1048575, 8388608], cap) * 3


def encode(x, bits):
    # The low digit is first. In each plane use row-major order,
    # skipping coordinates with no digit at that offset.
    x, bits = np.broadcast_arrays(x, bits)
    assert bits.min() >= 0 and bits.max() <= 24
    bias = np.where(bits > 0, 1 << np.maximum(bits - 1, 0), 0)
    val = x + bias
    assert (val >= 0).all() and (val < (1 << bits)).all()
    pieces = []
    for k in range(0, int(bits.max()), 3):
        active = bits > k
        half = 1 << (np.minimum(3, bits[active] - k) - 1)
        pieces.append((((val[active] >> k) & (2 * half - 1)) - half + 4).astype(np.uint8))
    return np.concatenate(pieces) if pieces else np.zeros(0, np.uint8)


def decode(raw, bits):
    val = np.zeros_like(bits)
    for k in range(0, int(bits.max()), 3):
        active = bits > k
        n = active.sum()
        half = 1 << (np.minimum(3, bits[active] - k) - 1)
        digit = raw[:n].astype(np.int64) - 4 + half
        assert (digit >= 0).all() and (digit < 2 * half).all()
        val[active] += digit << k
        raw = raw[n:]
    return val - np.where(bits > 0, 1 << np.maximum(bits - 1, 0), 0), raw


def fixed_layout(model):
    gs = np.frombuffer(model, "<i4", 28 * 2304).astype(np.int64).reshape(28, -1)
    assert ((gs[:3, :1024] ** 2).sum(axis=1) <= 7000**2).all()
    c, s = np.frombuffer(model, "i1", 4096, 28 * 9216 + 4096).astype(np.int64).reshape(2, 32, 64)[:, :27]
    p, both = classes(c, s)
    width_pair = 4 - np.log2(p).astype(np.int64) - both
    slots = (2 * ((width_pair + 2) // 3) + both).max(axis=0)
    assert slots.sum() == 126
    keep = np.arange(4)[None, :] < slots[:, None]
    plan = []
    layout = hashlib.sha256(keep.tobytes())
    columns = np.zeros(4, np.int64)
    for layer, g in enumerate(gs):
        for heads, gain in [(16, g[1024:1152]), (8, g[1152:1280])]:
            a, b = np.split((abs(gain) * 218942668 + 2**23) >> 24, 2)
            zmax = (np.hstack([abs(c) * a + abs(s) * b, abs(s) * a + abs(c) * b]) + 8) >> 4
            step = np.gcd(gain, 2**24)
            widths = (
                np.full(128, 21 if layer < 3 else 24, np.int64),
                width(zmax.max(axis=0)),
                24 - np.log2(step).astype(np.int64),
            )
            plan.append((widths, step, keep))
            layout.update(np.stack(widths).astype(np.uint8).tobytes())
            columns += heads * np.array([int(((w + 2) // 3).sum()) for w in widths] + [128])
    assert list(columns) == [678912, 502696, 594320, 86016]
    return plan, layout.hexdigest(), int(columns.sum())


def fixed_chunk(plan, x, z, r, t, p, par):
    widths, step, keep = plan
    heads, rows, _ = x.shape
    assert (r % step == 0).all()
    parts = []
    for a, b in zip([x, z, r // step], widths):
        bits = np.broadcast_to(b, (heads, 128))
        raw = np.stack([encode(row, bits) for row in a.transpose(1, 0, 2)])
        for i, line in enumerate(raw):
            value, unused = decode(line, bits)
            assert not len(unused) and np.array_equal(value, a[:, i])
        parts.append(raw)
    # Each of the 64 pairs owns constant positions in a 128-cell record.
    # Cells unused by a particular position or angle encode signed zero.
    lo, hi = np.split(t, 2, axis=2)
    u, v = lo // p, hi // p
    wide = (p == 1) & (par == 0)
    slots = np.stack(
        [
            np.where(wide, u % 8, (u >> par) + 4),
            np.where(wide, v % 8, (v >> par) + 4),
            np.where(wide, u // 8 + 4, 4 - (u & par)),
            np.where(wide, v // 8 + 4, 4),
        ],
        axis=-1,
    )
    assert slots.min() >= 0 and slots.max() <= 7 and (slots[:, :, ~keep] == 4).all()
    tail = np.full((heads, rows, 128), 4, np.uint8)
    tail[:, :, :126] = slots[:, :, keep]
    restored = np.full_like(slots, 4)
    restored[:, :, keep] = tail[:, :, :126]
    a, b, q, w = restored.transpose(3, 0, 1, 2).astype(np.int64)
    assert np.array_equal(lo, p * np.where(wide, a + 8 * (q - 4), ((a - 4) << par) - (q - 4)))
    assert np.array_equal(hi, p * np.where(wide, b + 8 * (w - 4), ((b - 4) << par) - (q - 4)))
    parts.append(tail.transpose(1, 0, 2).reshape(rows, -1))
    return np.hstack(parts)


def pack(stream):
    d = stream.reshape(-1, 8).astype(np.uint32)
    words = (d << (3 * np.arange(8, dtype=np.uint32))).sum(axis=1, dtype=np.uint32)
    packed = words.astype("<u4").view("u1").reshape(-1, 4)[:, :3].tobytes()
    w = np.frombuffer(packed, "u1").reshape(-1, 3).astype(np.uint32)
    words = w[:, 0] | (w[:, 1] << 8) | (w[:, 2] << 16)
    raw = ((words[:, None] >> (3 * np.arange(8, dtype=np.uint32))) & 7).astype(np.uint8).reshape(-1)
    assert np.array_equal(raw, stream)
    return packed, raw


def check_case(name, req, data, model):
    stats = exhaustive(model)
    counts = np.zeros(5, np.int64)
    plan, layout, stride = fixed_layout(model)
    blocks = []
    digest = hashlib.sha256()
    # Pack all cells continuously across layers, without padding the planes.
    chunks = []
    shapes = []

    def collect(x, gain, c, s):
        z, fused, sq = bridges.rotate(x, gain, c, s)
        u = np.frombuffer(sq, "<i8").reshape(x.shape[:2] + (1,))
        root = np.fromiter(map(math.isqrt, (32 * u + 4295).flat), np.int64).reshape(u.shape)
        scale = (2**31 + root) // (2 * root)
        m = gain * scale
        # Recompute both signed remainders from the full integer trace.
        y = (x * m + 2**23) >> 24
        r = x * m - (y << 24)
        a, b = np.split(y, 2, axis=2)
        t = np.concatenate([c * a - s * b, s * a + c * b], axis=2) - 16 * z
        l, h = np.split(t, 2, axis=2)
        assert abs(y).max() < 2**21
        # Values below are determined by the public metadata.
        cap = np.minimum(np.fromiter(map(math.isqrt, u.flat), np.int64).reshape(u.shape), 2**23)
        assert (5 * cap <= root).all() and (cap * scale <= 322122547).all()
        maxy = (abs(m) * cap + 2**23) >> 24
        a, b = np.split(maxy, 2, axis=2)
        maxz = (np.concatenate([abs(c) * a + abs(s) * b, abs(s) * a + abs(c) * b], axis=2) + 8) >> 4
        wx = np.broadcast_to(width(cap), x.shape)
        wz = width(maxz)
        step = np.gcd(m, 2**24)
        wr = 24 - np.log2(step).astype(np.int64)
        p, both = classes(c, s)
        w = 4 - np.log2(p).astype(np.int64) - both
        wh = np.broadcast_to(w, l.shape)
        par = np.broadcast_to(both, l.shape)
        assert (r % step == 0).all() and (t % np.concatenate([p, p], axis=2) == 0).all()
        assert (((l // p - h // p) & par) == 0).all()
        blocks.append(fixed_chunk(plan[len(blocks)], x, z, r, t, p, par))
        pieces = [
            encode(x, wx),
            encode(z, wz),
            encode(r // step, wr),
            encode((l // p) >> par, wh),
            encode((h // p) >> par, wh),
            encode(-((l // p) & par), par),
        ]
        counts[:3] += [len(piece) for piece in pieces[:3]]
        counts[3] += sum(map(len, pieces[3:]))
        counts[4] += x.size
        chunks.extend(pieces)
        shapes.append(((wx, wz, wr, wh, wh, par), (u, m, step, c, s, p), (x, z)))
        return z, fused, sq

    ref = bridges.compare(name, req, data, model, collect)
    stream = np.concatenate(chunks)
    pad = (-len(stream)) % 8
    packed, raw = pack(np.pad(stream, (0, pad), constant_values=4))
    digest.update(packed)
    raw = raw[: len(stream)]
    for widths, public, original in shapes:
        u, m, step, c, s, p = public
        rec = []
        for bits in widths:
            item, raw = decode(raw, bits)
            rec.append(item)
        x, z, e, l, h, bit = rec
        assert np.array_equal((x * x).sum(axis=2, keepdims=True), u)
        assert np.array_equal(x, original[0]) and np.array_equal(z, original[1])
        par = widths[-1]
        t0 = p * ((l << par) - bit)
        t1 = p * ((h << par) - bit)
        t = np.concatenate([t0, t1], axis=2)
        assert (t >= -8).all() and (t < 8).all()
        assert (((t0 // p - t1 // p) & par) == 0).all()
        r = e * step
        assert (r >= -(2**23)).all() and (r < 2**23).all()
        n = x * m - r
        assert abs(n).max() < 2**45
        a, b = np.split(n, 2, axis=2)
        # This check has no reference to the intermediate quotient y.
        assert np.array_equal(np.concatenate([c * a - s * b, s * a + c * b], axis=2), (16 * z + t) << 24)
    assert not len(raw)
    x, z, r, t, n = map(int, counts)
    assert n == 28 * 3072 * ref["rows"] and x + z + r + t == len(stream)
    # Check a second layout with all-zero unused rows and Akita padding.
    fixed = np.full(3 << 24, 4, np.uint8)
    assert len(blocks) == 56 and ref["rows"] <= 27
    fixed[: stride * ref["rows"]] = np.hstack(blocks).ravel()
    fixed_bytes, _ = pack(fixed)
    if target := os.getenv("AKITA_ROTATION_DIR"):
        (Path(target) / f"{name}.packed").write_bytes(fixed_bytes)
    return dict(
        request=name,
        rows=ref["rows"],
        **stats,
        coords=n,
        baseline=34 * n,
        without_y=26 * n,
        reduced_rotation=24 * n + t,
        reduced_gain=16 * n + t + r,
        x=x,
        z=z,
        normal_remainder=r,
        rotation_remainder=t,
        cells=len(stream),
        padding_cells=pad,
        bytes=len(packed),
        tables=(len(stream) + 2**24 - 1) // 2**24,
        packed_sha256=digest.hexdigest(),
        cells_per_row=stride,
        static_live=stride * ref["rows"],
        static_capacity=stride * 27,
        static_bytes=len(fixed_bytes),
        static_layout_sha256=layout,
        static_packed_sha256=hashlib.sha256(fixed_bytes).hexdigest(),
        output_sha256=ref["output_sha256"],
    )


for sample in bridges.samples():
    row = check_case(*sample)
    if row["request"] == "jp":
        writer = csv.DictWriter(sys.stdout, row, lineterminator="\n")
        writer.writeheader()
    writer.writerow(row)

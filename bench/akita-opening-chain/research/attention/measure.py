"""Exact Qwen3 attention measurements from the same public directory as the verifier.

The reference uses signed integer inputs and binary64 GEMMs whose absolute
partial sums are below 2^53. No timings from this file are used.
"""

import csv
import math
import struct
import sys
from pathlib import Path

import numpy as np

D = 128


def tensor(src, size):
    # Even when a high or low escape word is -32768, it cannot start a new cell.
    buf = src[: 3 * size]
    indices = []
    next_at = 0
    for i in np.flatnonzero(buf == -32768).tolist():
        if i < next_at:
            continue
        if i >= size + 2 * len(indices):
            break
        indices.append(i)
        next_at = i + 3
    end = size + 2 * len(indices)
    chunk = buf[:end].astype(np.int64)
    if indices:
        pos = np.asarray(indices)
        high = chunk[pos + 2] * 65536 + (chunk[pos + 1] & 65535)
        if ((high >= -32767) & (high <= 32767)).any():
            raise ValueError("unused escape")
        chunk[pos] = high
        chunk = np.delete(chunk, np.concatenate((pos + 1, pos + 2)))
    if len(chunk) != size or (abs(chunk) > (1 << 23)).any():
        raise ValueError("size or bounds")
    return chunk.reshape(-1, 1024), src[end:], len(indices)


def qr(x, g, c, s):
    v = x.reshape(len(x), -1, D)
    rad = (v * v).sum(axis=2) * 32 + 4295
    root = np.fromiter((math.isqrt(v) for v in rad.reshape(-1)), np.int64).reshape(
        rad.shape
    )
    scale = ((1 << 30) + root // 2) // root
    if int(abs(x).max()) * int(abs(g).max()) * int(scale.max()) >= (1 << 63) - (
        1 << 23
    ):
        raise ValueError("norm overflow")
    y = (v * scale[:, :, None] * g + (1 << 23)) >> 24
    a, b = np.split(y, 2, axis=2)
    out = (np.concatenate((a * c - b * s, b * c + a * s), axis=2) + 8) >> 4
    if np.max(abs(out)) >= (1 << 23):
        raise ValueError("rotated value")
    return out


def clipped_dot(x, y):
    if int(abs(x).max()) * int(abs(y).max()) * x.shape[1] > 2**53:
        raise OverflowError("inexact matrix")
    return (x.astype(np.float64) @ y.astype(np.float64)).astype(np.int64)


def public(root, name):
    src = root / name if name.startswith("p") else root / "pnext" / name
    reg = src if name.startswith("p") else root / "pnext"
    p, r = struct.unpack_from("<II", (src / "request").read_bytes())
    t = p + r - 1
    model = (reg / "model").read_bytes()
    gains = np.frombuffer(model, "<i4", 28 * 2304).reshape(28, -1)
    start = 28 * 9216 + 4096
    size = 128 * (1 << (t - 1).bit_length())
    co, si = (
        np.frombuffer(model, np.int8, size, start)
        .reshape(2, -1, 1, 64)
        .astype(np.int64)[:, :t]
    )
    lookup = np.frombuffer(model, np.int8, 4096, start + size).astype(np.int64)
    assert (lookup[:63] > 0).all() and lookup[0] == 127 and not lookup[63:].any()
    hints = np.memmap(src / "hints", dtype="<i2", mode="r")[t * 1024 :]
    for layer, gain in enumerate(gains):
        a = []
        escape = []
        for _ in range(6):
            x, hints, k = tensor(hints, t * 1024)
            a.append(x)
            escape.append(k)
        q = qr(np.concatenate(a[:2], axis=1), gain[1024:1152], co, si)
        k = qr(a[2], gain[1152:1280], co, si)
        v = a[3].reshape(t, 8, D)
        yield layer, t, q, k, v, lookup, escape
    assert len(hints) == r * (1 if name == "pmax" else 2)


def measure(root, result, artifacts, names):
    artifacts.mkdir(exist_ok=True)
    with (
        (result / "quotient.csv").open("w") as file,
        (result / "public.csv").open("w") as public_file,
    ):
        out, esc = (csv.writer(f, lineterminator="\n") for f in (file, public_file))
        esc.writerow(["case", "T", "layer", "Q0", "Q1", "K", "V", "O", "down"])
        out.writerow(
            [
                "case",
                "T",
                "layer",
                "head",
                "pairs",
                "nonzero",
                "zero_gap",
                "ties",
                "max_gap",
                "Qbits",
                "ge256",
                "ge512",
                "ge1024",
                "ge2048",
                "ge4096",
                "den_max",
                "round_max",
                "rounded_ties",
            ]
        )
        for name in names:
            print(name, flush=True)
            for layer, t, q, k, v, lookup, escape in public(root, name):
                esc.writerow([name, t, layer, *[t * 2048 + 4 * i for i in escape]])
                mask = np.tri(t, dtype=bool)
                for h in range(16):
                    query, key, values = q[:, h], k[:, h // 2], v[:, h // 2]
                    score = clipped_dot(query, key.T)
                    best = np.where(mask, score, -(2**62)).max(axis=1, keepdims=True)
                    diff = np.where(mask, best - score, -1)
                    gap = int(diff.max())
                    u = diff >> 20
                    live = u >= 0
                    assert np.array_equal(mask, live)
                    wt = np.where(live, lookup[u.clip(0, 4095)], 0)
                    den = wt.sum(axis=1, keepdims=True)
                    num = clipped_dot(wt, values)
                    a = (2 * num + den) // (2 * den)
                    low = 2 * num + den - 2 * den * a
                    high = 2 * den - 1 - low
                    assert (
                        min(low.min(), high.min()) >= 0
                        and max(low.max(), high.max()) < 254 * t
                    )
                    assert den.min() >= 127
                    assert np.array_equal(((u << 20) + (diff & ((1 << 20) - 1))), diff)
                    ties = (diff == 0).sum(axis=1)
                    out.writerow(
                        [
                            name,
                            t,
                            layer,
                            h,
                            mask.sum(),
                            (wt > 0).sum(),
                            ties.sum(),
                            (ties > 1).sum(),
                            gap,
                            (gap >> 20).bit_length(),
                            *[(u >= c).sum() for c in [256, 512, 1024, 2048, 4096]],
                            den.max(),
                            max(low.max(), high.max()),
                            (low == 0).sum(),
                        ]
                    )
                    if (
                        name in ("wiki00", "pmax", "p1024")
                        and layer in (0, 13, 27)
                        and h in (0, 15)
                    ):
                        # Raw public Q,K,V and the actual rounded attention.
                        payload = (
                            np.stack((query, key, values, a)).astype("<i4").tobytes()
                        )
                        (artifacts / f"{name}-{layer}-{h}").write_bytes(
                            lookup[:64].astype("u1").tobytes() + payload
                        )
                file.flush()
                public_file.flush()


if __name__ == "__main__":
    measure(*(Path(s) for s in sys.argv[1:4]), sys.argv[4:])

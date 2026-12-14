"""Count the public bridges. Check the *conditional* QK substitution of I0109.

Run with Python and NumPy. Output is CSV. No private weights or witnesses.
The arithmetic checks do not authenticate Q, K, their transforms or the substitute.
"""

import csv
import hashlib
import math
import struct
import sys
import tarfile
import zlib
from pathlib import Path

import numpy as np

results = Path(__file__).resolve().parents[2] / "results/qwen3-fold"
archive = results / "mlp.tar.xz"
assert hashlib.sha256(archive.read_bytes()).hexdigest() == (results / "mlp.sha256").read_text().split()[0]


def rotate(x, gain, c, s):
    # x is already rounded. Match the signed integer norm and Q4 rotation.
    assert np.abs(x).max() < 2**23
    assert np.abs(gain).max() <= 98816 and max(abs(c).max(), abs(s).max()) <= 16
    squares = (x * x).sum(axis=2)
    z = squares * 32 + 4295
    root = np.fromiter(map(math.isqrt, z.flat), np.int64).reshape(z.shape)
    scale = (2**31 + root) // (2 * root)
    assert int(abs(x).max()) * int(abs(gain).max()) * int(scale.max()) + 2**23 < 2**63
    assert root.min() >= 65 and scale.max() <= 16519105 and squares.max() <= 2**53
    numerator = x * gain * scale[..., None] + 2**23
    # Control only. Replace two roundings with one at the very end.
    raw = numerator - 2**23
    assert int(abs(raw).max()) * 32 + 2**27 < 2**63
    lo, hi = np.split(raw, 2, axis=2)
    fused = (np.concatenate([lo * c - hi * s, hi * c + lo * s], axis=2) + 2**27) >> 28
    y, r = np.divmod(numerator, 2**24)
    assert np.array_equal((y << 24) + r, numerator)
    assert abs(y).max() < 2**23
    lo, hi = np.split(y, 2, axis=2)
    numerator = np.concatenate([lo * c - hi * s, hi * c + lo * s], axis=2) + 8
    out, r = np.divmod(numerator, 16)
    assert np.array_equal((out << 4) + r, numerator)
    assert abs(out).max() < 2**23
    return out, fused, squares.astype("<u8").tobytes()


def compressed(data):
    blob = zlib.compress(data, level=6)
    assert zlib.decompress(blob) == data
    return len(blob)


def compare(name, req, data, model, transform=rotate):
    p, r = struct.unpack_from("<II", req)
    t = p + r - 1
    gains = np.frombuffer(model, "<i4", 28 * 2304).astype(np.int64).reshape(28, -1)
    offset = 28 * 9216 + 4096
    co, si = np.frombuffer(model, "i1", 4096, offset).astype(np.int64).reshape(2, 1, 32, 64)[:, :, :t]
    exp = np.frombuffer(model, "u1", 4096, offset + 4096).astype(np.int64)
    idx = 2048 * t
    replacement = bytearray(data[:idx])
    sizes = {"embedding": idx, "q": 0, "k": 0, "v": 0, "o": 0, "down": 0, "winners": 4 * r}
    future = np.triu(np.ones((t, t), bool), 1)
    carried = np.tril(np.ones((t, t), bool))
    carried[:, 0] = False
    out = hashlib.sha256()
    max_abs = 0
    total = 0
    diff = np.zeros(4, dtype=np.int64)

    def channel(kind):
        nonlocal idx
        vals = np.empty(t * 1024, np.int64)
        start = idx
        for i in range(len(vals)):
            (x,) = struct.unpack_from("<h", data, idx)
            idx += 2
            if x == -32768:
                (x,) = struct.unpack_from("<i", data, idx)
                idx += 4
                assert not -32767 <= x <= 32767
            vals[i] = x
        sizes[kind] += idx - start
        return vals.reshape(t, 8, 128).transpose(1, 0, 2)

    # Bounded deterministic coefficients to test the identities over Z.
    # They are not transcript challenges. Key weights are shared by all heads.
    rng = np.random.default_rng(109)
    b = rng.choice([-1, 1], size=(1, t, 1))
    for layer in range(28):
        g = gains[layer]
        q, fq, sq = transform(np.concatenate([channel("q"), channel("q")]), g[1024:1152], co, si)
        k, fk, sk = transform(channel("k"), g[1152:1280], co, si)
        diff[0] += np.count_nonzero(fq != q) + np.count_nonzero(fk != k)
        k = k.repeat(2, axis=0)
        assert max(abs(fq).max(), abs(fk).max()) < 2**23
        fused_scores = fq @ fk.repeat(2, axis=0).swapaxes(1, 2)
        start = idx
        v = channel("v").repeat(2, axis=0)
        channel("o")
        channel("down")
        scores = q @ k.swapaxes(1, 2)
        relative = q @ (k - k[:, :1]).swapaxes(1, 2)
        assert np.array_equal(relative, scores - scores[:, :, :1])
        values = relative[:, carried]
        max_abs = max(max_abs, int(abs(values).max()))
        assert max_abs < 2**54
        packed = values.astype("<i8").tobytes()
        packed = np.frombuffer(packed, "u1").reshape(-1, 8)[:, :7].tobytes()
        total += len(packed)
        replacement.extend(sq + sk + packed + data[start:idx])
        u = np.frombuffer(packed, "u1").reshape(-1, 7)
        sign = np.where(u[:, 6:] >= 128, 255, 0).astype("u1")
        decoded = np.hstack((u, sign)).view("<i8").reshape(16, -1)
        assert np.array_equal(decoded, values)
        alt = np.zeros_like(scores)
        alt[:, carried] = decoded

        def attention(s, values):
            peak = np.where(future, -(2**62), s).max(axis=2, keepdims=True)
            addr = np.where(future, 0, ((peak - s) >> 20).clip(0, 4095))
            w = np.where(future, 0, exp[addr])
            d = w.sum(axis=2, keepdims=True)
            assert d.min() > 0
            return addr, w, (2 * (w @ values) + d) // (2 * d)

        orig = attention(scores, v)
        test = attention(alt, v)
        fused = attention(fused_scores, v)
        diff[1:] += [np.count_nonzero(x != y) for x, y in zip(orig, fused)]
        assert all(np.array_equal(x, y) for x, y in zip(orig, test))
        out.update(test[-1].astype("<i4").tobytes())

        a = rng.choice([-1, 1], size=(16, t, 1))
        d = rng.choice([-1, 1], size=(1, 1, 128))
        scan = np.cumsum(b * (k - k[:, :1]), axis=1)
        # With t <= 27, these per-head sums have magnitude <= t(t+1)/2 * 2^54.
        assert t <= 27
        lhs = (alt * a * b.swapaxes(1, 2)).sum(axis=(1, 2))
        assert np.array_equal(lhs, (a * q * scan).sum(axis=(1, 2)))
        suffix = b * np.cumsum(a[:, ::-1], axis=1)[:, ::-1]
        suffix[:, 0] -= suffix.sum(axis=1)
        assert np.array_equal((a * d * scan).sum(axis=(1, 2)), (suffix * d * k).sum(axis=(1, 2)))

    assert idx + 4 * r == sum(sizes.values()) == len(data)
    assert total == 28 * 56 * t * (t - 1)
    replacement.extend(data[idx:])
    norms = 28 * 24 * t * 8
    assert len(replacement) == len(data) - sizes["q"] - sizes["k"] + total + norms
    return dict(
        request=name,
        rows=t,
        response=r,
        **sizes,
        hints=len(data),
        qk=sizes["q"] + sizes["k"],
        differences=total // 7,
        delta_bytes=total,
        max_abs=max_abs,
        norm_bytes=norms,
        hints_if_replaced=len(replacement),
        zlib_hints=compressed(data),
        zlib_if_replaced=compressed(replacement),
        zlib_version=zlib.ZLIB_RUNTIME_VERSION,
        extra_cells=28 * 3072 * t * 34,
        extra_packed=28 * 3072 * t * 34 * 3 // 8,
        fused_qk_changed=diff[0],
        fused_addresses_changed=diff[1],
        fused_weights_changed=diff[2],
        fused_outputs_changed=diff[3],
        heads=28 * 16,
        outputs=28 * 16 * t * 128,
        output_sha256=out.hexdigest(),
    )


def samples():
    with tarfile.open(archive) as f:
        for name in ("jp", "en"):
            yield (
                name,
                *(f.extractfile(f"mlp-{name}/{key}").read() for key in ("request", "hints", "model")),
            )


if __name__ == "__main__":
    for sample in samples():
        record = compare(*sample)
        if record["request"] == "jp":
            writer = csv.DictWriter(sys.stdout, record, lineterminator="\n")
            writer.writeheader()
        writer.writerow(record)

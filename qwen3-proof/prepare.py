"""Convert one pinned Qwen3 BF16 checkpoint. No model code is executed."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np

CHECKPOINT = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
K, V = 1024, 151936
TILES = 149 + 28 * 21


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_checkpoint(path):
    if sha(path) != CHECKPOINT:
        raise ValueError("Expected Qwen3-0.6B BF16 model.safetensors " + CHECKPOINT)
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        h = json.loads(f.read(n))

    def read(key, start=0, end=None):
        a = h[key + ".weight"]
        if a["dtype"] != "BF16":
            raise ValueError("Expected BF16")
        x = np.memmap(path, "<u2", "r", offset=8+n+a["data_offsets"][0], shape=tuple(a["shape"]))
        return (x[start:end].astype("<u4") << 16).view("<f4")

    return read


def grid(x, bits):
    return np.floor(np.ldexp(x.astype(np.float64), bits) + .5).astype("<i4")


def pack(x, bits):
    a = np.ldexp(x, bits)
    lo, hi = a.min(axis=0), a.max(axis=0)
    s = np.zeros(K, "u1")
    while True:
        f = np.ldexp(1., s)
        more = (hi >= 32767.5*f) | (lo < -32768.5*f)
        if not more.any():
            break
        s[more] += 1
    if int(s.max()) > 15:
        raise ValueError("shift")
    return grid(x, bits-s.astype(int)), s


def envelope(matrix, radius):
    s = np.einsum("ij,ij->i", matrix, matrix, dtype=np.int64)
    return np.fromiter((math.isqrt(radius**2 * int(v)) for v in s), "<i8")


def product(a, v):
    b = abs(a.astype("<i8"))
    if int(b.max()) * int(v.max()) * len(v) >= 1 << 63:
        # Use arbitrary precision for a loose envelope.
        return max(sum(int(x)*int(y) for x, y in zip(row, v)) for row in b)
    return int((b @ v).max())


def labels(target):
    # Consecutive runs of the pair of SiLU codes. The two tails are exact rules.
    t = 16 << 18
    x = np.arange(-t, t+1, dtype=float) / (1 << 18)
    y = x / (1 + np.exp(-x))
    a, b = grid(y, 5), grid(y, 8)
    if [hashlib.sha256(z).hexdigest() for z in (a, b)] != [
        "3ea383fa4f3e3a53080e4b47e00c4cda3a6ef48843b4c1ad0b632e34daa80ee4",
        "18ddfd53a74e721770f2a1b107992a17aeba5aba54111ef553b710d5e882420a",
    ]:
        raise ValueError("SiLU labels")
    idx = np.r_[0, 1+np.flatnonzero((np.diff(a) != 0) | (np.diff(b) != 0))]
    target.write(struct.pack("<I", len(idx)))
    np.stack((idx-t, a[idx], b[idx]), 1).astype("<i4").tofile(target)


def convert(file, dest):
    read = read_checkpoint(file)
    dest.mkdir(exist_ok=True, parents=True)
    weights = dest / "tiles.bin"
    info = dest / "constants.bin"
    shifts, gains, corrections, bounds = [], [], [], []
    with weights.open("wb") as w, info.open("wb") as m:
        def tile(x):
            if x.shape[1] != K or x.shape[0] % K:
                raise ValueError("tile shape")
            short = x.astype("<i2")
            for i, j in np.argwhere(x != short):
                corrections.append((w.tell()//2 + int(i)*K + int(j), int(x[i,j])-int(short[i,j])))
            short.tofile(w)

        for i in range(0, V, 4096):
            block = grid(read("model.embed_tokens", i, min(V, i+4096)), 10)
            tile(np.pad(block, ((0, -len(block) % K), (0, 0))))
        grid(read("model.norm"), 10).astype("<i2").tofile(m)
        for l in range(28):
            def get(key):
                return read(f"model.layers.{l}." + key)

            def attention(key):
                return get("self_attn." + key)

            # Q, K, V are stored on a per-input-column grid.
            r = get("input_layernorm")
            a = []
            for name in ("q_proj", "k_proj", "v_proj"):
                code, shift = pack(attention(name)*r, 16)
                shifts.append(shift)
                tile(code)
                a.append((envelope(code << shift, 32786) + 32768) >> 16)
            o = grid(attention("o_proj"), 12)
            tile(o.T)
            # Gate codes and the two retained diagonals of Up, Down.
            r = get("post_attention_layernorm")
            code, shift = pack(get("mlp.gate_proj")*r, 10)
            shifts.append(shift)
            tile(code)
            gate = envelope(code << shift, 8209)
            up = grid(get("mlp.up_proj")*r, 12)
            down = grid(get("mlp.down_proj"), 12)
            u, d = (up+4) >> 3, (down+4) >> 3
            u1, d1 = up-8*u, down-8*d
            for z in (u, u1, d.T, d1.T):
                tile(z)
            # All arithmetic envelopes are derived from the unabridged integer rows.
            au, bu = [envelope(z, 8209) for z in (u, u1)]
            f, g = (gate+512) >> 10, (gate+4096) >> 13
            high, low = au*f+bu*g, au*g
            vo = product(o, np.repeat(a[2].reshape(8, 128), 2, axis=0).ravel()) * 4096
            ff = product(d, high) + product(d1, low)
            bounds.append([l, *(int(x.max()) for x in a), vo, int(gate.max()),
                           int(au.max()), int(bu.max()), int(high.max()), int(low.max()), ff])
            # Paired head gains. See the g26 calibration.
            gain = np.array([attention("q_norm"), attention("k_norm")], float).reshape(2, 2, 64)
            first, second = np.linalg.norm(gain, axis=1)
            ratio = np.sqrt(second / first)
            gains.append(grid(gain*26*np.stack((ratio, 1/ratio))[:, None, :], 4))

        if w.tell() != 2*TILES*K*K or len(corrections) != 3:
            raise ValueError("registration shape")
        if any(max(row[1:4]) >= 1 << 21 or max(row[4], row[-1]) >= 1 << 61 or
               max(row[5:8]) >= 1 << 34 or max(row[8:10]) >= 1 << 54 for row in bounds):
            raise ValueError("integer envelope")
        np.stack(shifts).astype("u1").tofile(m)
        gain = np.array(gains, "<i2")
        if hashlib.sha256(gain).hexdigest() != "607a8246d947f2831903f909257eec210fdf301502101012ebe4e901283262b9":
            raise ValueError("head gain")
        gain.tofile(m)
        theta = np.arange(1024)[:, None] * 1000000**(-np.arange(0, 128, 2)/128)
        grid(np.stack((np.cos(theta), np.sin(theta)), 1), 8).astype("<i2").tofile(m)
        tau = 64*math.sqrt(128)*(26/16)**2
        grid(np.exp(-np.arange(131072)/tau), 12).astype("<i2").tofile(m)
        for i, delta in corrections:
            m.write(struct.pack("<Ii", i, delta))
        labels(m)
    cols = "layer,q,k,v,attention,gate,u0,u1,high,low,ffn"
    np.savetxt(dest/"bounds.csv", np.array(bounds, "<i8"), "%d", delimiter=",", header=cols, comments="")
    for path in (info, weights):
        print(sha(path), path.name, path.stat().st_size)
    print("Exact signed corrections", corrections)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("safetensors", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.safetensors, args.output)

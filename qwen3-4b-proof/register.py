"""Convert the pinned 4B BF16 files. Only immutable integer tables enter the registration."""
import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
FILES = {
    "model-00001-of-00003.safetensors": "75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6",
    "model-00002-of-00003.safetensors": "0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1",
    "model-00003-of-00003.safetensors": "7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
}
K, H, V, T = 512, 2560, 151936, 1024
HIGH, LOW = 2686977279, 168428799

if not __debug__:
    raise RuntimeError("enable registration checks")


def checkpoint(folder):
    weights = {}
    for filename, expected in FILES.items():
        path = folder / filename
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"wrong revision for {filename}")
            if filename == "tokenizer.json":
                continue
            f.seek(0)
            n = int.from_bytes(f.read(8), "little")
            for key, r in json.loads(f.read(n)).items():
                if key != "__metadata__":
                    assert r["dtype"] == "BF16" and key not in weights
                    i, j = r["data_offsets"]
                    assert j-i == 2*math.prod(r["shape"])
                    weights[key] = np.memmap(path, "<u2", "r", offset=8+n+i, shape=tuple(r["shape"]))
    assert len(weights) == 398
    return lambda key: weights["model."+key+".weight"]


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def real(x):
    return (x.astype("<u4") << 16).view("<f4").astype(float)


def bits(x, e):
    return np.floor(np.ldexp(x, e)+0.5).astype("<i4")


def cap(x, limit):
    sq = np.einsum("ij,ij->i", x, x, dtype=np.int64)
    return np.fromiter((math.isqrt(int(a)*limit) for a in sq), "<i8")


def ceiling(x, a):
    # Exact nonnegative products using short integer limbs.
    y = np.abs(x.astype(float))
    w = 53-(int(y.max())*y.shape[1]).bit_length()
    assert w > 0 and a.min() >= 0
    z = np.zeros(len(x), dtype=object)
    for i in range(0, int(a.max()).bit_length(), w):
        p = y @ ((a >> i) & ((1 << w)-1)).astype(float)
        assert p.max() < 1 << 53
        z += p.astype(np.int64).astype(object)*(1 << i)
    return int(z.max())


def projection(x):
    # All output channels of one head share the largest required shift.
    s = np.zeros(len(x), dtype="<i8")
    active = np.arange(len(x))
    for power in range(16):
        z = bits(x[active], 16-power)
        ok = (z.max(1)<32768) & (z.min(1)>=-32768) & (cap(z, HIGH)<2147450880)
        s[active[ok]] = power
        active = active[~ok]
        if not len(active):
            break
    assert not len(active)
    s[:] = np.repeat(s.reshape(-1, 128).max(1), 128)
    z = bits(x, 16-s[:, None])
    a = cap(z, HIGH)
    assert a.max() < 2147450880
    return z, s, ((a+32768) >> 16) << s


def runs():
    t = 16 << 18
    x = np.arange(-t, t+1, dtype=float)/(1 << 18)
    y = x/(1+np.exp(-x))
    f, g = bits(y, 5), bits(y, 8)
    assert digest(g) == "18ddfd53a74e721770f2a1b107992a17aeba5aba54111ef553b710d5e882420a"
    i = np.flatnonzero(np.r_[True, (f[1:] != f[:-1]) | (g[1:] != g[:-1])])
    assert len(i) == 4769
    return np.stack([i-t, f[i], g[i]], 1).astype("<i4")


def convert(get, weights, out):
    heads, shifts, edits, bounds = [], [], [], []
    first = 0
    sha = hashlib.sha256()

    def emit(x, up=False):
        nonlocal first
        rows, cols = x.shape
        tiled = np.ascontiguousarray(x.reshape(rows//K,K,cols//K,K).transpose(0,2,1,3)).ravel()
        b = tiled.astype("<i2")
        wide = np.flatnonzero(tiled != b)
        if len(wide):
            assert up
            edits.extend((first+int(i), int(tiled[i])-int(b[i])) for i in wide)
        sha.update(b)
        weights.write(memoryview(b).cast("B"))
        first += len(tiled)

    radii = np.zeros(297*K, "<u2")
    table = get("embed_tokens")
    assert table.shape == (V,H)
    for i in range(0,V,4096):
        w = bits(real(table[i:i+4096]), 12)
        sq = np.einsum("ij,ij->i", w, w, dtype=np.int64)
        r = np.array([math.isqrt(int(a)-1)+1 for a in sq], dtype="<i8")
        assert r.max() <= 6575
        radii[i:i+len(r)] = r
        emit(np.pad(w, ((0, -len(w)%K),(0,0))))
    del table
    assert digest(radii[:V].astype("<i8")) == "54152fbc6b43ae9b4613b16b3f2038c1c250f9d6ace4ae89f6477d4564db79dc"
    final = bits(real(get("norm")), 10)
    assert abs(final).max() == 9984
    theta = np.arange(T)[:, None] * 5000000**(-np.arange(0,128,2)/128)
    phase = bits(np.stack([np.cos(theta), np.sin(theta)]), 8)
    mass = bits(np.exp(-np.arange(131072)/(64*math.sqrt(128)*(26/16)**2)), 12)
    for i in range(36):
        assert first == (1485+i*385)*K*K

        def read(key):
            return real(get(f"layers.{i}."+key))

        pre = read("input_layernorm")
        post = read("post_attention_layernorm")
        head = np.stack([read("self_attn."+k+"_norm") for k in "qk"]).reshape(2,2,64)
        a, b = np.linalg.norm(head, axis=1)
        factor = np.sqrt(b/a)
        gain = bits(head*26*np.stack([factor,1/factor])[:,None,:],4)
        assert abs(gain).max() < 32768
        heads.append(gain)
        row = dict(layer=i, gain_sha256=digest(gain.astype("<i8")),
                   phase_sha256=digest(phase.astype("<i8")), mass_sha256=digest(mass))
        for k in "qkv":
            z, e, bounds_z = projection(read("self_attn."+k+"_proj")*pre)
            assert z.shape == (4096 if k=="q" else 1024, H)
            emit(z)
            shifts.append(e[::128])
            row[k+"_sha256"] = digest(z.astype("<i8"))
            row[k+"_exp_sha256"] = digest(e)
            row[k+"_cap"] = int(bounds_z.max())
        vb = np.repeat(bounds_z.reshape(8,128),4,axis=0).ravel()*4096
        o = bits(read("self_attn.o_proj"),12)
        emit(o.T)
        row["o_cap"] = ceiling(o, vb) << 6
        g = bits(read("mlp.gate_proj")*post,10)
        emit(g)
        gc = cap(g, LOW)
        del g
        u = bits(read("mlp.up_proj")*post,12)
        emit(u, True)
        uc = cap(u, LOW)
        del u
        d = bits(read("mlp.down_proj"),12)
        emit(d.T)
        prod = uc*((gc+512) >> 10)
        row.update(gate_cap=int(gc.max()), up_cap=int(uc.max()),
                   multiply_cap=int(prod.max()), down_cap=ceiling(d,prod))
        assert gc.max() < 1 << 30 and uc.max() < 1 << 30 and prod.max() < 1 << 53
        assert max(row["o_cap"],row["down_cap"]) + (1 << 57) < 1 << 63
        bounds.append(row)
        print("layer",i,"edits",len(edits), file=sys.stderr, flush=True)
        del d
    assert first == 15345*K*K and len(edits) == 54
    pad = bytes(2*K*K)
    for _ in range(16384-15345):
        sha.update(pad)
        weights.write(pad)
    constants = b"".join([final.astype("<i2").tobytes(),np.concatenate(shifts).astype("u1").tobytes(),
                          np.stack(heads).astype("<i2").tobytes(),phase.astype("<i2").tobytes(),
                          mass.astype("<i2").tobytes(),radii.tobytes(),
                          b"".join(struct.pack("<Ii",i,v) for i,v in edits),runs().tobytes()])
    out.mkdir(exist_ok=True)
    (out/"constants.bin").write_bytes(constants)
    meta = dict(weights=sha.hexdigest(), constants=hashlib.sha256(constants).hexdigest(),
                corrections=edits,bounds=bounds)
    (out/"conversion.json").write_text(json.dumps(meta,indent=2)+"\n")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    source = checkpoint(args.checkpoint)
    args.out.mkdir(exist_ok=True)
    with (args.out/"weights.bin").open("wb") as f:
        report = convert(source, f, args.out)
    print(report["weights"],report["constants"])

"""Reference Qwen3 Q10 generation, all-position causal replay and proof inputs.
The 28 block exports are produced by bench/qwen3_segment_input.py.
"""

import hashlib
import io
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from gate import GateTables
from tokenizers import Tokenizer

L, WIDTH, V = 28, 1024, 151936
stream = sys.argv[1:2] == ["--stream"]
paired = "--six" in sys.argv[4:]
compressed = paired or "--mlp" in sys.argv[4:]
chat = stream or compressed or "--chat" in sys.argv[6:]
bound = int(sys.argv[sys.argv.index("--panels")+1]) if "--panels" in sys.argv[4:] else 0
if bound and (not paired or not stream or bound not in (54, 216, 1024)):
    raise ValueError("panels require --stream, --six and a registered row capacity")
prefix = "--prefix" in sys.argv[4:]
next_only = "--next" in sys.argv[4:]
if next_only and (prefix or bound != 1024):
    raise ValueError("next-token statement requires its own 1024-position plan")
tiled = next_only or prefix or "--tiled" in sys.argv[4:]
if (prefix and bound!=1024) or (tiled and not bound):
    raise ValueError("tiled vocabulary requires panels, prefix requires 1024 positions")
limit = (bound-1).bit_length() if bound else 0
limit = (1 << limit) if bound else (32 if chat else 8)
reply_cap = 1 if next_only else 1001 if prefix else {54: 24, 216: 96, 1024:128}.get(bound,12)
panels = (bound+26)//27 if bound else 1
lower = (28*42*bound + 149*9*reply_cap + 16383)//16384 if bound else 3
if stream:
    work, request_path = map(Path, sys.argv[2:4])
    output = sys.stdout.buffer
    sys.stdout = sys.stderr
else:
    checkpoint, work, exporter = map(Path, sys.argv[1:4])
    work.mkdir(exist_ok=True)
    cfg = json.loads((checkpoint / "config.json").read_text())
    assert (
        cfg["tie_word_embeddings"] and cfg["num_hidden_layers"] == L and cfg["eos_token_id"] == 151645
    )
    tok = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
known = stream or sys.argv[4:5] == ["--request"]
if known:
    request = (request_path if stream else Path(sys.argv[5])).read_bytes()
    P, R = struct.unpack("<II", request[:8])
    ids = np.frombuffer(request[8:], "<u4").tolist()
    assert len(ids) == P + R and max(ids) < V
    prompt = ids[:P]
else:
    text = sys.argv[4] if len(sys.argv) > 4 else "The capital of France"
    prompt = tok.encode(text, add_special_tokens=False).ids
    P, R = len(prompt), 4
    ids = list(prompt)
T = P + R - 1
if chat:
    if prefix and (P,R)!=(24,1001):
        raise ValueError("expected a 24-token prompt and 1001 predictions")
    if next_only and (P, R) != (1024, 1):
        raise ValueError("expected exactly 1024 prompt tokens and one prediction")
    if (not (prefix or next_only) and ids[-1]!=151645) or 151645 in ids[P:-1]:
        raise ValueError("expected the first generated stop at the end")
    fits = T <= (bound or (27 if compressed else 30)) and R <= reply_cap
else:
    fits = T <= 8 and L * T * 54 + R * 149 * 9 <= 2**14
if P < 1 or R < 1 or not fits:
    raise ValueError("request exceeds the selected catalog")
control = not known or "--check" in sys.argv[4 if stream else 6:]


def pack(a, t):
    out = a.astype("<" + t)
    assert np.array_equal(a, out)
    return out.tobytes()


def sha(a):
    return hashlib.sha256(a).hexdigest()


def save(name, a):
    (work / name).write_bytes(a)
    print(name, len(a), sha(a), flush=True)


def matrix(g, w):
    # Every product and every possible partial sum is exactly representable.
    assert int(abs(g).max()) * int(max(abs(int(w.min())), abs(int(w.max())))) * w.shape[1] < (1 << 52)
    return (g.astype(np.float64) @ w.astype(np.float64).T).astype(np.int64)


def norm(x, g):
    rad = (x * x).sum(axis=-1) * (4096 // x.shape[-1]) + 4295
    root = np.array([math.isqrt(int(v)) for v in rad.ravel()], np.int64).reshape(rad.shape)
    reciprocal = ((65536 << 14) + root // 2) // root
    assert int(abs(x).max()) * int(abs(g).max()) * int(reciprocal.max()) < 2**62
    return (x * reciprocal[..., None] * g + (1 << 23)) >> 24


def rotate(x, offset):
    a, b = np.split(x, 2, axis=-1)
    c, s = (u[offset : offset + len(x), None] for u in (co, si))
    return (np.concatenate((a * c - b * s, b * c + a * s), axis=-1) + 8) >> 4


def rounded(x, n):
    return (x + (1 << (n - 1))) >> n


def read_tables():
    m = checkpoint / "model.safetensors"
    with m.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))

    def get(name):
        meta = header["model." + name + ".weight"]
        assert meta["dtype"] == "BF16"
        bits = np.memmap(
            m,
            mode="r",
            dtype="<u2",
            offset=8 + size + meta["data_offsets"][0],
            shape=tuple(meta["shape"]),
        )

        def cast(x):
            raw = np.floor((x.astype(np.uint32) << 16).view(np.float32).astype(np.float64) * 1024 + 0.5)
            assert abs(raw).max() < 32768
            return raw.astype(np.int16)

        return np.concatenate([cast(a) for a in np.array_split(bits, 32)])

    return get("embed_tokens"), get("norm").astype(np.int64)


if stream:
    # The registered Q10 tiles are the only offline model used here.
    # Do not open a previously stored trace, gap, bridge or digit file.
    params = []
    with (work / "model").open("rb") as f:

        def read(fmt, *shape):
            return np.fromfile(f, "<" + fmt, math.prod(shape)).reshape(shape).astype(np.int64)

        for l in range(L):
            tiles = np.memmap(work / f"w{l:02}.i16", mode="r", dtype="<i2", shape=(16, 1024, 1024))

            def horizontal(a):
                return np.concatenate(list(a), axis=1)

            m = [
                tiles[:2].reshape(2048, 1024),
                tiles[2],
                tiles[3],
                horizontal(tiles[4:6]),
                tiles[6:9].reshape(3072, 1024),
                tiles[9:12].reshape(3072, 1024),
                horizontal(tiles[12:15]),
            ]
            params.append((m, [read("i4", n) for n in [1024, 128, 128, 1024]]))
        final_gain = read("i4", 1024)
        co, si = read("i1", limit, 64), read("i1", limit, 64)
        exp, silu = read("u1", 4096), read("i2", 513)
        assert not f.read(1)
    vocab = np.vstack(
        [
            np.memmap(work / f"w{l:02}.i16", mode="r", dtype="<i2", shape=(16384, 1024))
            for l in range(28, 38)
        ]
    )[:V]
else:
    vocab, final_gain = read_tables()
    assert vocab.shape == (V, WIDTH)

    def emit_weights(l, a):
        assert len(a) <= 16
        w = np.zeros((16, 1024, 1024), np.int16)
        for i, b in enumerate(a):
            w[i, : len(b)] = b
            assert np.array_equal(w[i, : len(b)], b)
        assert -2048 <= w.min() <= w.max() < 2048
        save(f"w{l:02}.i16", pack(w, "i2"))

    copy = work / "parameters.bin"
    if copy.exists():
        raise ValueError("use a fresh directory")
    subprocess.run(
        [
            sys.executable,
            exporter,
            checkpoint,
            copy,
            *map(str, prompt + [0] * (limit - P)),
            "--layers",
            "28",
            "--compact-nonlinear",
        ],
        check=True,
    )
    params = []
    constants = []
    with copy.open("rb") as f:

        def get(*shape):
            return np.fromfile(f, "<i8", math.prod(shape)).reshape(shape)

        for l in range(L):
            assert f.read(8) == b"QWEN3S13"
            meta = get(13)
            assert (
                tuple(meta[:7]) == (limit, 1024, 16, 8, 128, 3072, 24)
                and tuple(meta[8:10]) == (4295, 20)
                and meta[12] == 30
            )
            tables = get(limit, 64), get(limit, 64), get(4096), get(513)
            if l == 0:
                co, si, exp, silu = tables
                assert np.array_equal(get(limit, 1024)[:P], vocab[prompt])
            else:
                assert all(np.array_equal(x, y) for x, y in zip(tables, (co, si, exp, silu)))
            weights = [
                get(a, b)
                for a, b in [
                    (2048, 1024),
                    (1024, 1024),
                    (1024, 1024),
                    (1024, 2048),
                    (3072, 1024),
                    (3072, 1024),
                    (1024, 3072),
                ]
            ]
            gains = get(1024), get(128), get(128), get(1024)
            constants.extend(pack(a, "i4") for a in gains)
            tiles = [
                m[r : r + 1024, c : c + 1024]
                for m in weights
                for r in range(0, len(m), 1024)
                for c in range(0, m.shape[1], 1024)
            ]
            assert len(tiles) == 15
            emit_weights(l, tiles)
            params.append(([m.astype(np.int16) for m in weights], gains))
    copy.unlink()
    for q in range(10):
        a = q * 16384
        emit_weights(L + q, [vocab[i : i + 1024] for i in range(a, min(a + 16384, V), 1024)])
    constants.extend(
        [pack(final_gain, "i4"), pack(co, "i1"), pack(si, "i1"), pack(exp, "u1"), pack(silu, "i2")]
    )
    save("model", b"".join(constants))


profile = stream and bound and "--attention-counts" in sys.argv[4:]
if profile:
    print("attention,layer,head,terms,live,qabs,kabs,vabs,score_bound,narrow_queries,den_max,narrow_av")


def forward(ids, consume, cache=None, offset=0):
    hidden = vocab[ids].astype(np.int64)
    n = len(ids)
    end = offset + n
    for l, (m, (gi, gq, gk, go)) in enumerate(params):
        x = norm(hidden, gi)
        a = [matrix(x, w) for w in m[:3]]
        q, k, v = [rounded(r, 10).reshape(n, -1, 128) for r in a]
        q = rotate(norm(q, gq), offset)
        k = rotate(norm(k, gk), offset)
        if cache is not None:
            if offset:
                oldk, oldv = cache[l]
                k, v = np.vstack((oldk, k)), np.vstack((oldv, v))
            cache[l] = k, v
        att = np.zeros((n, 16, 128), np.int64)
        for h in range(16):
            sc = matrix(q[:, h], k[:, h // 2])
            mask = np.arange(end)[None, :] <= np.arange(offset, end)[:, None]
            peak = np.where(mask, sc, -(2**62)).max(axis=1, keepdims=True)
            wt = np.where(mask, exp[((peak - sc) >> 20).clip(0, 4095)], 0)
            den = wt.sum(axis=1, keepdims=True)
            if profile and cache is None:
                qa = abs(q[:, h])
                ka = abs(k[:, h // 2]).max(axis=0)
                vmax = abs(v[:, h // 2]).max()
                cap = (qa.max(axis=0) * ka).sum()
                safe = ((qa * ka).sum(axis=1) < 2**31).sum()
                print("attention", l, h, mask.sum(), (wt != 0).sum(), qa.max(), ka.max(), vmax,
                      cap, safe, den.max(), (vmax * den < 2**31).sum(), sep=",", flush=True)
            num = matrix(wt, v[:, h // 2].T) if bound else wt @ v[:, h // 2]
            assert den.min() > 0
            att[:, h] = (2 * num + den) // (2 * den)
        o = matrix(att.reshape(n, -1), m[3])
        hidden = hidden + rounded(o, 10)
        y = norm(hidden, go)
        gate = matrix(y, m[4])
        up = matrix(y, m[5])
        g = rounded(gate, 16)
        act = silu[g.clip(-256, 256) + 256] + np.maximum(0, g - 256)
        gated = rounded(act * rounded(up, 10), 4)
        down = matrix(gated, m[6])
        hidden = hidden + rounded(down, 10)
        consume(l, np.hstack([*a, o, gate, up, down]), hidden)
    return hidden


def scores(last):
    x = norm(last, final_gain)
    return np.hstack([matrix(x, b) for b in np.array_split(vocab, 32)])


# Direct words for the signed-digit Akita table. No raw products reach the verifier.
def digits(a, shift, tops=None):
    if shift:
        z = a + (1 << (shift - 1))
        blocks = [((z >> k) & 7) - 4 for k in range(0, shift - 1, 3)] + [((z >> (shift - 1)) & 1) - 1]
        assert np.array_equal(
            sum(d * (1 << (3 * j)) for j, d in enumerate(blocks))
            + (292 if shift == 10 else 18724)
            + (rounded(a, shift) << shift),
            a,
        )
    else:
        assert a.min() >= 0 and a.max() < 1 << 27
        blocks = [((a >> k) & 7) - 4 for k in range(0, 27, 3)]
    if tops is not None:
        tops.append(blocks.pop().astype(np.int8))
    return pack(np.stack(blocks, axis=1), "i1")


def encode(a):
    # -32768 is a canonical escape to a signed 32-bit integer.
    b = a.ravel()
    bad = (b <= -32768) | (b >= 32768)
    base = np.where(bad, -32768, b).astype("<i2")
    if not bad.any():
        return base.tobytes()
    out = bytearray()
    pos = 0
    for i in np.flatnonzero(bad):
        out.extend(base[pos : i + 1].tobytes())
        out.extend(struct.pack("<i", int(b[i])))
        pos = i + 1
    out.extend(base[pos:].tobytes())
    return bytes(out)


reference = [[hashlib.sha256(),hashlib.sha256()] if bound else [] for _ in range(L)]


def retain(l, a, h):
    if not bound:
        reference[l].append((a, h))
    else:
        for digest, x in zip(reference[l], (a, h)):
            digest.update(np.ascontiguousarray(x, "<i8"))


def compare(l, a, h):
    if bound:
        for digest, x in zip(reference[l], (a, h)):
            assert hashlib.sha256(np.ascontiguousarray(x, "<i8")).digest() == digest.digest()
    else:
        left, right = zip(*reference[l])
        assert np.array_equal(a, np.vstack(left)) and np.array_equal(h, np.vstack(right))
    reference[l].clear()



mlx = []
if tiled and "--mlx" in sys.argv[4:]:
    mlx = (work/"mlx-tiles.sha256").read_text().splitlines()
    assert len(mlx)==149
reference_scores = [hashlib.sha256() for _ in range(149)] if control and tiled else []
outputs = []
if control:
    # Ordinary autoregressive decoding. No response tokens are supplied here.
    expected = ids[:] if known else None
    ids = prompt[:]
    cache = [None] * L
    for r in range(R):
        off = 0 if not r else len(ids) - 1
        hidden = forward(ids[off:], retain, cache, off)
        head = scores(hidden[-1:])[0]
        y = rounded(head, 10)
        best = int(np.argmax(y))
        print(
            "decoded",
            r,
            "position",
            len(ids) - 1,
            "id",
            best,
            "" if stream else repr(tok.decode([best])),
            "score",
            y[best],
            "ties",
            int((y == y[best]).sum()),
            flush=True,
        )
        if tiled:
            for index,h in enumerate(reference_scores):
                h.update(pack(head[1024*index:1024*(index+1)],"i8"))
        else:
            outputs.append(head)
        ids.append(best)
    assert expected is None or ids == expected
    print("prompt", ids[:P], "response", ids[P:], "" if stream else repr(tok.decode(ids[P:])), flush=True)
if not stream:
    save("request", struct.pack("<II", P, R) + pack(np.array(ids), "u4"))

gates = [GateTables(max(1, min(27, T-27*j)), silu, paired) for j in range(panels)] if compressed else []
total = lower + 3 * panels if paired else 7 if compressed else 4 if chat else 1
with (
    io.BytesIO() if stream else (work / "hints").open("wb") as hints,
    io.BytesIO() if stream else (work / "digits.i8").open("wb") as witness,
):
    base = 0

    def send_chunk(index):
        global base
        padding = (1 << 24) - (witness.tell() - base)
        assert padding >= 0
        witness.write(bytes(padding))
        if stream:
            # Two little-endian four-digit keys per three bytes, with
            # the same signed offset used by the Akita block decoder.
            raw = np.frombuffer(witness.getbuffer(), np.int8).reshape(-1, 8)
            for offset in range(0, len(raw), 1 << 15):
                x = (raw[offset : offset + (1 << 15)] + 4).astype(np.uint8)
                assert x.max() < 8
                x = x.T
                output.write(
                    np.stack(
                        [
                            x[0] | (x[1] << 3) | (x[2] << 6),
                            (x[2] >> 2) | (x[3] << 1) | (x[4] << 4) | (x[5] << 7),
                            (x[5] >> 1) | (x[6] << 2) | (x[7] << 5),
                        ],
                        axis=1,
                    ).tobytes()
                )
            del raw
            output.flush()
            witness.seek(0)
            witness.truncate()
        base = witness.tell()
        print("emitted table", index, "padding", padding, flush=True)

    completed = 0

    def send_low(data):
        global completed
        if not paired:
            witness.write(data)
            return
        # A layer or a vocabulary tile can cross the end of a table.
        left = (1 << 24) - (witness.tell() - base)
        if len(data) >= left:
            witness.write(data[:left])
            completed += 1
            send_chunk(completed)
            data = data[left:]
        witness.write(data)

    hints.write(pack(vocab[ids[:-1]], "i2"))

    def emit(l, a, hidden):
        if control:
            compare(l, a, hidden)
        for j, table in enumerate(gates):
            if 27*j < T:
                table.emit(l, a[27*j:27*j+27])
        tops = [] if paired else None
        for c, row in enumerate(np.split(a, 12, axis=1)):
            shift = 16 if 5 <= c <= 7 else 10
            if not gates or c < 5 or c == 11:
                hints.write(encode(rounded(row, shift)))
            send_low(digits(row, shift, tops))
            if paired and c % 2:
                for j, table in enumerate(gates):
                    if 27*j < T:
                        table.tops(l, c // 2, *(x[27*j:27*j+27] for x in tops))
                tops.clear()
        print("layer", l, "hidden", hidden.min(), hidden.max(), sha(pack(hidden, "i4")), flush=True)
        if chat and not paired and l in (9, 19, 27):
            send_chunk(l // 10 + 1)

    # Write the proof's exact signed cells during the masked pass. Discard
    # a layer's unrounded products as soon as its bridges are encoded.
    if tiled:
        hidden = forward(ids[:-1], emit)[P-1:]
        x = norm(hidden, final_gain)
        labels = np.array(ids[P:], np.int64)
        # Compute just the claimed entries. Every score including each
        # claimed entry is recomputed and checked in the ordered tile pass.
        wins = (x * vocab[labels].astype(np.int64)).sum(axis=1)
        hints.write(pack(wins, "i4"))
        threshold = (1024 * rounded(wins,10) + 511)[:,None]
        worst = 0
        best = np.full(R, -2**62, dtype=np.int64)
        first = np.zeros(R, dtype=np.int64)
        raw_digest = hashlib.sha256()
        for index in range(149):
            start = 1024*index
            end = min(start+1024,V)
            tile = matrix(x,vocab[start:end])
            raw = hashlib.sha256(pack(tile,"i8")).digest()
            raw_digest.update(raw)
            if control:
                assert raw == reference_scores[index].digest()
            logits = rounded(tile,10)
            if mlx:
                assert hashlib.sha256(pack(logits,"i4")).hexdigest() == mlx[index]
            i = logits.argmax(axis=1)
            top = logits[np.arange(R),i]
            first = np.where(top>best,start+i,first)
            best = np.maximum(best,top)
            ok = np.where((labels>=start)&(labels<end))[0]
            assert np.array_equal(tile[ok,labels[ok]-start],wins[ok])
            gap = threshold - 1024*(np.arange(start,end)[None,:]<labels[:,None]) - tile
            if gap.min()<0 or gap.max()>=1<<27:
                raise ValueError("invalid winner or gap does not fit in 27 bits")
            worst = max(worst,int(gap.max()))
            if end-start<1024:
                gap = np.pad(gap, ((0,0),(0,1024-end+start)),constant_values=4*((1<<27)-1)//7)
            send_low(digits(gap,0))
        if not np.array_equal(first,labels):
            raise ValueError("incorrect first maximum")
        print("tiled",T,"raw products",T*12288*L,"hidden coordinates",T*WIDTH*L,
              "head products",R*V,"max gap",worst,"cached",control,"mlx",bool(mlx),
              "tile digest",raw_digest.hexdigest(),flush=True)
    else:
        logits = scores(forward(ids[:-1], emit)[P - 1 :])
        if not np.array_equal(rounded(logits, 10).argmax(axis=1), ids[P:]):
            raise ValueError("the supplied continuation is not the greedy output")
        if control:
            assert np.array_equal(logits, np.array(outputs))
            print(
                "cached vs prefill",
                L,
                T,
                "raw products",
                T * 12288 * L,
                "hidden coordinates",
                T * WIDTH * L,
                "head products",
                R * V,
                flush=True,
            )
        wins = logits[np.arange(R), ids[P:]]
        hints.write(pack(wins, "i4"))
        gap = (
            1024 * rounded(wins, 10)[:, None]
            + 511
            - 1024 * (np.arange(V)[None, :] < np.array(ids[P:])[:, None])
            - logits
        )
        print(
            "max gap",
            int(gap.max()),
            "winning gaps",
            *gap[np.arange(R), ids[P:]],
            "head hash",
            sha(pack(logits, "i8")),
            flush=True,
        )
        assert gap.min() >= 0 and gap.max() < 1 << 27
        pad = np.pad(gap, ((0, 0), (0, 149 * 1024 - V)), constant_values=4 * ((1 << 27) - 1) // 7)
        for tile in np.split(pad, 149, axis=1):
            send_low(digits(tile, 0))
    live = (L * T * 54 + R * 149 * 9) * WIDTH
    if paired:
        live = (L * T * 42 + R * 149 * 9) * WIDTH
        assert (completed << 24) + witness.tell() - base == live and live <= lower << 24
        for i in range(completed, lower):
            send_chunk(i + 1)
    else:
        assert witness.tell() - base == (149 * R * 9 * WIDTH if chat else live)
        send_chunk(4 if chat else 1)
    if gates:
        for j, panel in enumerate(gates):
            for t, table in enumerate(panel.data):
                witness.write(table.tobytes())
                send_chunk(total - 3 * (panels-j) + 1 + t)
        live += 28 * T * 3072 * gates[0].lanes
    if stream:
        output.write(hints.getbuffer())
        output.flush()
    print("live", live, "padding", (total << 24) - live)
if stream:
    sys.exit(0)
for name in ["digits.i8", "hints"]:
    path = work / name
    h = hashlib.sha256()
    with path.open("rb") as f:
        while part := f.read(1 << 20):
            h.update(part)
    print(name, path.stat().st_size, h.hexdigest())

"""Run inside data/. prep and verify stay local. Only materialize and attach run on the GPU host."""

import hashlib
import mmap
import struct
import sys
from hashlib import shake_128, shake_256
from pathlib import Path

P = 2**64 - 59
G = 2**64 - 2**32 + 1
C = 2**18
M = 1532920


def sha(b):
    return hashlib.sha256(b).digest()


def pair(x, y):
    return struct.pack("<II", x, y)


def word(b, i):
    return struct.unpack_from("<Q", b, 8 * i)[0]


def matrix(pages):
    def u(x):
        return x.to_bytes(8, "little")

    def encode(k, v):
        return u(len(k)) + k + u(len(v)) + v

    prefix = b"".join(
        encode(k, v)
        for k, v in [
            (b"domain", b"akita/commitment/public-field-stream"),
            (b"derivation", b"shake256-paged-v1"),
            (b"page_field_elements", u(4096)),
            (b"seed", u(0xDEADBEEFCAFEBABE) + bytes(24)),
            (b"field", P.to_bytes(32, "big")),
        ]
    )
    return b"".join(shake_256(prefix + encode(b"page", u(i))).digest(4096 * 8) for i in range(pages))


def cases():
    for n in (29, 28, 30):
        for B in (24, 1):
            yield n, B, Path(f"c{n}b{B}")


def tree(blobs):
    B = len(blobs)
    assert B in (1, 24)
    n = 1 if B == 1 else 32
    leaves = [sha(bytes([1, c]) + bytes(30) + data) for c, data in enumerate(blobs)]
    leaves += [bytes([3, c]) + bytes(30) for c in range(B, n)]
    paths = [b""] * B
    level = 0
    while len(leaves) > 1:
        for c in range(B):
            paths[c] += leaves[(c >> level) ^ 1]
        leaves = [sha(b"\2" + bytes(31) + leaves[i] + leaves[i + 1]) for i in range(0, len(leaves), 2)]
        level += 1
    return leaves[0], paths


def inclusion(c, data, path):
    root = sha(bytes([1, c]) + bytes(30) + data)
    for i in range(0, len(path), 32):
        other = path[i : i + 32]
        root = sha(b"\2" + bytes(31) + (other + root if c & 1 else root + other))
        c >>= 1
    return root


def request(w, c):
    h = hashlib.sha256()
    for i in range(3 * c, 3 * c + 3):
        h.update(w[8 * i * 4 * C : 8 * (i * 4 * C + C)])
    return pair(c, 1) + h.digest()


def header(n, B):
    return b"sampled-weight/fixture/v2" + pair(n, B) + sha(Path("cycles").read_bytes())


def inputs(n, B, w):
    root, paths = tree([request(w, c) for c in range(B)])
    seal = sha(header(n, B) + root)
    return seal, select(n, seal), paths


def select(n, seal):
    k = 2 ** (n - 22)
    length = {28: 4 * C, 29: 2 * C, 30: 3 * C // 2}[n] // k
    indices = []
    for s in range(k):
        counter = 0
        while True:
            x = word(sha(seal + pair(s, counter)), 0)
            if x < 2**64 // length * length:
                break
            counter += 1
        j = s * length + x % length
        if n > 28 and j >= C:
            j += C
        indices.append(j)
    return struct.pack(f"<{k}I", *indices)


def attach(d, n):
    setup = Path(sys.argv[4]) / f"dense{n}"
    key = (setup / "parameters").read_bytes()
    master = Path("matrix").read_bytes()[: 8 * word(key, 1)]
    st = (d / "statement").read_bytes()
    assert len(st) == 32 + 16 * (n + 1) and key.count(b"\xab" * 32) == 1
    aux = key[16:].replace(b"\xab" * 32, st[:32])
    buf = key[:16] + master + aux[: -16 * (n + 1)] + st[32:]
    if (setup / "work").exists():
        (d / "work").write_bytes((setup / "work").read_bytes())
    (d / "layout-0").write_bytes((setup / "layout-0").read_bytes())
    (d / "input").write_bytes(buf)


def add(x, y):
    return ((x[0] + y[0]) % P, (x[1] + y[1]) % P)


def sub(x, y):
    return ((x[0] - y[0]) % P, (x[1] - y[1]) % P)


def mul(x, y):
    return ((x[0] * y[0] + 2 * x[1] * y[1]) % P, (x[0] * y[1] + x[1] * y[0]) % P)


def scalar(x, t):
    return (x[0] * t % P, x[1] * t % P)


def ext(b):
    v = list(struct.iter_unpack("<QQ", b))
    assert all(max(a) < P for a in v)
    return v


def eq(j, pt):
    a = (1, 0)
    for i, x in enumerate(pt):
        a = mul(a, x if (j >> i) & 1 else sub((1, 0), x))
    return a


def split(n, B, width, paths, trace):
    # Only the distributor reads all messages. Each checker receives a single view.
    k = 1 << (n - 22)
    block = (36 if width == 11 else 90) * 8 * k
    out = paths.copy()
    for size in [block] + [48] * 21:
        chunk = [trace[i * size : (i + 1) * size] for i in range(B)]
        trace = trace[size * B :]
        _, branch = tree(chunk)
        for c in range(B):
            out[c] += chunk[c] + branch[c]
    assert len(trace) == 16 * (B + 1)
    return [v + trace[16 * c : 16 * (c + 1)] + trace[-16:] for c, v in enumerate(out)]


def verify(c, n, B, width, tag, req, own, view, st, paired=None):
    # own is this member's three RS-extended response rows, computed by the local checker.
    assert 0 <= c < B and (paired or len(own) == 3 * 4 * C * 8)
    depth = 0 if B == 1 else 5 * 32

    def pop(size):
        nonlocal view
        assert len(view) >= size
        v, view = view[:size], view[size:]
        return v

    seal = sha(tag + inclusion(c, req, pop(depth)))
    lg = n - 22
    k = 1 << lg
    if paired:
        checked, rep = paired[:2]
        assert seal == checked
        seal = sha(seal + pair(rep, 2))
    else:
        j = struct.unpack(f"<{k}I", select(n, seal))
    digits, D, bands, nb = {11: (6, 18, 1, 0), 13: (5, 15, 3, 2)}[width]
    size = 2 * D * bands * k * 8
    td = pop(size)
    v = struct.unpack(f"<{size // 8}Q", td)
    rows = M if bands == 1 else 2**19
    for a in range(3):
        for i in range(digits):
            for h in range(bands):
                start = ((a * digits + i) * bands + h) * 2 * k
                assert max(v[start : start + 2 * k]) <= min(M - h * rows, rows) * (
                    2 ** min(width, 64 - i * width) - 1
                ) * (2**32 - 1)
        if paired:
            continue
        for s in range(k):
            x = sum(
                v[2 * (((a * digits + i) * bands + h) * k + s) + l] << (width * i + 32 * l)
                for i in range(digits)
                for h in range(bands)
                for l in range(2)
            )
            assert x % G == word(own, a * 4 * C + j[s])
    state = sha(sha(seal + struct.pack("<I", width)) + inclusion(c, td, pop(depth)))
    mix = shake_128(state).digest(16 * (1 + lg + nb + D * B))
    a = ext(mix)
    z, b, e, alpha = a[0], a[1 : 1 + lg], a[1 + lg : 1 + lg + nb], a[1 + lg + nb :]
    wts = [mul(eq(s, b), t) for s in range(k) for t in (sub((1, 0), z), z)]
    acc = (0, 0)
    for i in range(D):
        for h in range(bands):
            f = (0, 0)
            for ix, wt in enumerate(wts):
                f = add(f, scalar(wt, v[(i * bands + h) * 2 * k + ix]))
            acc = add(acc, mul(mul(alpha[c * D + i], eq(h, e)), f))
    rand = b""
    for i in range(21):
        buf = pop(48)
        state = sha(state + inclusion(c, buf, pop(depth)))
        rand += state[:16]
        r = ext(state[:16])[0]
        a, b0, g = ext(buf)
        assert add(a, b0) == acc
        acc = add(add(a, mul(r, sub(b0, a))), mul(mul(r, sub(r, (1, 0))), g))
    last = pop(32)
    factors = ext(last)
    assert not view and mul(*factors) == acc
    point = mix[:16] + rand + mix[16 : 16 * (1 + lg)]
    # The plane-major PCS lays out the 21 row variables before the limb bit.
    if paired and len(paired) == 3:
        assert paired[2] == "planar"
        expected = sha(b"public-planes/v1" + state) + rand + mix[:16] + mix[16 : 16 * (1 + lg)]
    else:
        expected = state + point
    if st is None:
        return mix[16 * (1 + lg) :], point, last, expected + last[-16:]
    assert st == expected + last[-16:]
    # sampled-data.cpp derives the private left factor from the public coefficient schedule.
    return mix[16 * (1 + lg) :] + point, last


def check_views(d, n, B, width, w):
    seal, idx, paths = inputs(n, B, w)
    assert (d / "seal").read_bytes() == seal and (d / "indices").read_bytes() == idx
    t = (d / "rounds").read_bytes()
    st = (d / "statement").read_bytes()
    views = split(n, B, width, paths, t)
    tag = header(n, B)
    left = b""
    controls = 0
    previous = None
    for c, v in enumerate(views):
        req = request(w, c)
        own = memoryview(w)[96 * C * c : 96 * C * (c + 1)]
        check = lambda req, v, st: verify(c, n, B, width, tag, req, own, v, st)
        common, last = check(req, v, st)
        left += last[:16]
        if c:
            assert common == previous
        previous = common
        if c == 0:
            # Different request, T entry, sumcheck, terminal, context, point, shared value and paths.
            off = (36 if width == 11 else 90) * 8 * 2 ** (n - 22)
            depth = 0 if B == 1 else 160
            cases = [
                (0, 0),
                (1, depth),
                (1, off + 2 * depth),
                (1, len(v) - 1),
                (2, 0),
                (2, 32),
                (2, len(st) - 1),
            ]
            if depth:
                cases += [(1, 0), (1, off + depth), (1, off + 2 * depth + 48)]
            for which, k in cases:
                args = [req, v, st]
                h = args[which]
                args[which] = h[:k] + bytes([h[k] ^ 1]) + h[k + 1 :]
                try:
                    check(*args)
                except AssertionError:
                    controls += 1
                else:
                    raise ValueError("changed transcript accepted")
            if B > 1:
                try:
                    check(req, views[1], st)
                except AssertionError:
                    controls += 1
                else:
                    raise ValueError("substituted member")
    (d / "check").write_bytes(common + left + last[-16:])
    print(
        f"{d} views={B} dots={B * 3 * 2 ** (n - 22)} checked_rounds={B * 21} edits_rejected={controls} view_bytes={len(v)} trace_bytes={len(t)} sha256={sha(t + st).hex()}",
        flush=True,
    )


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "materialize":
        m = matrix(2048)
        assert sha(m) == Path("matrix.digest").read_bytes()
        Path("matrix").write_bytes(m)
    elif action == "attach":
        attach(Path(sys.argv[2]), int(sys.argv[3]))
    elif action in ("prep", "verify"):
        assert __debug__
        if action == "prep":
            m = matrix(2048)
            Path("matrix.digest").write_bytes(sha(m))
            for n in (28, 29, 30):
                d = Path(f"dense{n}")
                q = (d / "input").read_bytes()
                cap = 8 * word(q, 1)
                assert m[:cap] == q[16 : 16 + cap]
                (d / "parameters").write_bytes(q[:16] + q[16 + cap :])
        with open("responses", "rb") as f:
            w = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            for n, B, d in cases():
                if len(sys.argv) > 2 and d.name not in sys.argv[2:]:
                    continue
                if action == "prep":
                    d.mkdir(exist_ok=True)
                    seal, idx, _ = inputs(n, B, w)
                    (d / "seal").write_bytes(seal)
                    (d / "indices").write_bytes(idx)
                    print(d, len(idx) // 4, seal.hex())
                else:
                    for width in (11, 13):
                        check_views(d / f"d{width}", n, B, width, w)
    else:
        raise ValueError(action)

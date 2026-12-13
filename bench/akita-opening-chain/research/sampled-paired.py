"""Join the first member seals to the packed H100 bridge and return each member's proved targets."""

import runpy
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

api = runpy.run_path(str(Path(__file__).with_name("sampled-check.py")))
sha, pair, word, tree, split, verify = (api[x] for x in ("sha", "pair", "word", "tree", "split", "verify"))
C, G = api["C"], api["G"]
S, L, P = 142, 57, 147364
offset = 2155905152
m = Path("connected")
model = Path("model-id").read_bytes()
if __name__ == "__main__":
    assert model == sha(Path("cycles").read_bytes())


def header(B):
    return b"sampled-weight/projected/v1" + model + pair(B, 29) + pair(S, L) + pair(P, 2)


def inputs(B):
    req = [pair(c, 13) + (m / f"m{c}" / "digest").read_bytes() for c in range(B)]
    root, paths = tree(req)
    tag = header(B)
    seal = sha(tag + root)
    return tag, seal, req, paths, *selected(seal)


def selected(seal):
    j = []
    for s in range(S + L):
        h, k, N, base = (s, S, C, 0) if s < S else (s - S, L, P, 2 * C)
        start = h * N // k
        size = (h + 1) * N // k - start
        ctr = 0
        while True:
            x = word(sha(seal + pair(s, ctr)), 0)
            if x < 2**64 // size * size:
                break
            ctr += 1
        j.append(base + start + x % size)
    ids = [(j[i] - i * C // S) + ((j[i + 1] - (i + 1) * C // S) << 16) for i in range(0, S, 2)] + j[S:]
    return struct.pack("<199I", *j), struct.pack("<128I", *ids)


def put(path, blob, make):
    if make:
        path.write_bytes(blob)
    else:
        assert path.read_bytes() == blob


def target(t, sums):
    assert len(t) == 36864
    v = struct.unpack("<4608Q", t)
    # Decode each of the two 32-bit inner products separately. Only a parity
    # column combines them into one 64-bit word.
    acc = []
    for a in range(3):
        z = []
        for s in range(128):
            halves = [sum(v[(a * 6 + i) * 256 + 2 * s + l] << (11 * i) for i in range(6)) for l in range(2)]
            if s < 71:
                z.extend((x - offset * sums[a]) % G for x in halves)
            else:
                z.append((halves[0] + (halves[1] << 32)) % G)
        acc.append(z)
    return b"".join(struct.pack("<QQQ", *a) for a in zip(*acc))


def run(B, action):
    tag, seal, req, paths, cols, ids = inputs(B)
    case = Path(f"c29b{B}")
    case.mkdir(exist_ok=True)
    make = action == "prep"
    put(case / "indices", ids, make)
    put(case / "columns", cols, make)
    commonT = None
    for rep in range(2):
        d = case / f"r{rep}"
        d.mkdir(exist_ok=True)
        put(d / "seal", sha(seal + pair(rep, 2)), make)
        put(d / "indices", ids, make)
        if make:
            continue
        t = (d / "rounds").read_bytes()
        ordering = (seal, rep, "planar") if (case / "planar").is_file() else (seal, rep)
        st = (d / "statement").read_bytes()
        views = split(29, B, 11, paths, t)
        if not rep:
            commonT = t[: B * 36864]
        assert commonT == t[: B * 36864]
        left = b""
        rejects = 0
        previous = None
        for c, v in enumerate(views):
            replay = lambda q, u, w: verify(c, 29, B, 11, tag, q, None, u, w, ordering)
            common, last = replay(req[c], v, st)
            if c:
                assert previous == common
            previous = common
            left += last[:16]
            if not c:
                depth = 160 if B > 1 else 0
                for idx, k in [(0, 9), (1, depth), (1, depth * 2 + 36864), (1, len(v) - 1), (2, 0), (2, 32)]:
                    args = [req[c], v, st]
                    x = args[idx]
                    args[idx] = x[:k] + bytes([x[k] ^ 1]) + x[k + 1 :]
                    try:
                        replay(*args)
                    except AssertionError:
                        rejects += 1
                    else:
                        raise ValueError("accepted invalid view")
                if B > 1:
                    try:
                        replay(req[c], views[1], st)
                    except AssertionError:
                        rejects += 1
                    else:
                        raise ValueError("wrong path")
            if rep:
                continue
            out = case / f"m{c}"
            out.mkdir(exist_ok=True)
            sums = struct.unpack_from("<3Q", Path("sums").read_bytes(), 24 * c)
            own = target(v[160 if B > 1 else 0 :][:36864], sums)
            for file in ["digest", "first"]:
                put(out / file, (m / f"m{c}" / file).read_bytes(), action == "prove")
            put(out / "indices", cols, action == "prove")
            put(out / "targets", own, action == "prove")
            if action == "prove":
                # Extra oracle, absent from the verifier.
                with open("responses", "rb") as f:
                    f.seek(c * 3 * 4 * C * 8)
                    z = f.read(3 * 4 * C * 8)
                expected = b"".join(
                    z[8 * (4 * C * h + j) : 8 * (4 * C * h + j + 1)]
                    for (j,) in struct.iter_unpack("<I", cols)
                    for h in range(3)
                )
                assert expected == own
        put(d / "check", common + left + last[-16:], action == "prove")
        print(
            f"batch={B} repeat={rep} views={B} edits_rejected={rejects} transcript={sha(t + st).hex()}",
            flush=True,
        )
        if action == "verify":
            subprocess.run([sys.argv[3], d, "29", str(B)], check=True)
            subprocess.run(
                [sys.argv[4], sys.argv[5], d, "29", "verify", case]
                + (["require-parts"] if rep == 0 and B == 24 else []),
                check=True,
            )
    if make:
        print(f"B={B} columns={len(cols) // 4} seal={seal.hex()}")
        return

    def member(c):
        return subprocess.check_output([sys.argv[2], action, case / f"m{c}", str(c)]).decode()

    with ThreadPoolExecutor(3) as pool:
        for s in pool.map(member, range(B)):
            print(s, end="", flush=True)


if __name__ == "__main__":
    assert __debug__ and sys.argv[1] in ("prep", "prove", "verify")
    for b in (1, 24):
        run(b, sys.argv[1])

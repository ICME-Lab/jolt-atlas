"""Issue per-member packets or verify them with no sibling transcript and no cyclic model.
Usage: sampled-single.py issue DIR, or from DIR: sampled-single.py verify LINK CHECK FIXTURE CATALOG [B C].
The trusted public anchors are verifier inputs. Recompute them independently before accepting an archive.
"""

import runpy
import shutil
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

assert __debug__
a = runpy.run_path(str(Path(__file__).with_name("sampled-paired.py")))
api = a["api"]


def framed(items):
    return b"".join(struct.pack("<I", len(data)) + data for data in items)


def decode(buf):
    items = []
    for _ in range(7):
        assert len(buf) >= 4
        n = struct.unpack_from("<I", buf)[0]
        assert 0 < n <= len(buf) - 4
        items.append(buf[4 : 4 + n])
        buf = buf[4 + n :]
    assert not buf
    return items


def issue(out, B):
    base = Path(f"c29b{B}")
    dest = out / f"b{B}"
    dest.mkdir(exist_ok=True, parents=True)
    tag, seal, req, paths, columns, indices = a["inputs"](B)
    assert columns == (base / "columns").read_bytes() and indices == (base / "indices").read_bytes()
    for f in ("trusted", "indices", "planar"):
        shutil.copyfile(base / f, dest / f)
    reps = [base / "r0", base / "r1"]
    views = [a["split"](29, B, 11, paths, (d / "rounds").read_bytes()) for d in reps]
    common = 36864 + (320 if B == 24 else 0)
    for c in range(B):
        m = base / f"m{c}"
        assert views[0][c][:common] == views[1][c][:common]
        items = [(m / f).read_bytes() for f in ("first", "digest", "second")]
        items.extend([views[0][c], views[1][c][common:]])
        items.extend((d / "proof").read_bytes() for d in reps)
        (dest / f"client{c}.bin").write_bytes(framed(items))
    shutil.copyfile("model-id", out / "model-id")


def bootstrap(work):
    # Pick one client for each selection. The public digest and the model data
    # come from the deterministic fixture, never from an untrusted packet.
    assert a["model"] == a["sha"]((work / "cycles").read_bytes())
    for B, c in ((1, 0), (24, 7)):
        anchor = Path(f"b{B}")
        _, digest, _, v0, *_ = decode((anchor / f"client{c}.bin").read_bytes())
        req = a["pair"](c, 13) + digest
        seal = a["sha"](a["header"](B) + api["inclusion"](c, req, v0[: 0 if B == 1 else 160]))
        columns, idx = a["selected"](seal)
        case = work / f"c29b{B}"
        case.mkdir(exist_ok=True)
        (case / "indices").write_bytes(idx)
        (case / "columns").write_bytes(columns)
        (case / "planar").touch()


def inspect(member):
    B, c = member
    assert B in (1, 24) and 0 <= c < B
    anchor = Path(f"b{B}").resolve()
    packet = (anchor / f"client{c}.bin").read_bytes()
    first, digest, second, v0, v1, pcs0, pcs1 = decode(packet)
    depth = 0 if B == 1 else 160
    common = 36864 + 2 * depth
    req = a["pair"](c, 13) + digest
    tag = a["header"](B)
    seal = a["sha"](tag + api["inclusion"](c, req, v0[:depth]))
    columns, idx = a["selected"](seal)
    assert (anchor / "indices").read_bytes() == idx
    # The anchor is independent of the packet. Only the public schedule,
    # model id, selected positions and 256-byte payload are needed here.
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for key, data in (("first", first), ("second", second), ("digest", digest), ("indices", columns)):
            (d / key).write_bytes(data)
        for i, (v, proof) in enumerate(((v0, pcs0), (v0[:common] + v1, pcs1))):
            alpha, point, last, st = a["verify"](c, 29, B, 11, tag, req, None, v, None, (seal, i, "planar"))
            opening = d / f"r{i}"
            opening.mkdir()
            for key, data in (
                ("indices", idx),
                ("statement", st),
                ("proof", proof),
                ("payload", (anchor / "trusted").read_bytes()),
            ):
                (opening / key).write_bytes(data)
            (d / "left").write_bytes(alpha[288 * c : 288 * (c + 1)] + point + last[:16])
            subprocess.run([check, "member", d / "left", str(c)], check=True)
            subprocess.run(
                [fixture, catalog, opening, "29", "verify", anchor], check=True, stdout=subprocess.DEVNULL
            )
        # This file is generated solely from the public coefficient rule.
        y = a["target"](v0[depth : depth + 36864], struct.unpack_from("<3Q", sums, 24 * c))
        (d / "targets").write_bytes(y)
        subprocess.run([link, "verify", d, str(c)], check=True, stdout=subprocess.DEVNULL)
    return f"B={B} c={c} bytes={len(packet)} first={len(first)} second={len(second)} view={len(v0) + len(v1)} openings={len(pcs0) + len(pcs1)} verified sha256={a['sha'](packet).hex()}"


if __name__ == "__main__":
    if sys.argv[1] == "bootstrap":
        bootstrap(Path(sys.argv[2]))
    elif sys.argv[1] == "issue":
        for b in (1, 24):
            issue(Path(sys.argv[2]), b)
    else:
        assert sys.argv[1] == "verify"
        link, check, fixture, catalog = [Path(x).resolve() for x in sys.argv[2:6]]
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([check, "sums"], cwd=tmp, check=True)
            sums = (Path(tmp) / "sums").read_bytes()
        members = (
            [(b, c) for b in (1, 24) for c in range(b)]
            if len(sys.argv) == 6
            else [tuple(map(int, sys.argv[6:]))]
        )
        with ThreadPoolExecutor(3) as pool:
            for s in pool.map(inspect, members):
                print(s, flush=True)

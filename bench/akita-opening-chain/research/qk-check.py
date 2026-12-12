"""End-to-end tests. Run after plan, batch-plan and qk-input.py."""

import shutil
import subprocess
import sys
import tempfile
import time
import statistics
from pathlib import Path
import numpy as np

binary, root = [Path(x).resolve() for x in sys.argv[1:]]
grouped = (root / "combined").exists()


def run(mode, folder, *args, reject=False):
    start = time.perf_counter()
    result = subprocess.run(
        [binary, mode, folder, *args], cwd=folder, capture_output=True, text=True
    )
    elapsed = (time.perf_counter() - start) * 1000
    if reject:
        if result.returncode != 1 or "Error:" not in result.stderr:
            raise RuntimeError((result.returncode, result.stdout, result.stderr))
        return
    if result.returncode:
        raise RuntimeError((result.returncode, result.stderr))
    print(result.stdout.strip(), f"wall_ms={elapsed:.2f}", flush=True)
    if mode != "setup":
        return float(result.stdout.split("online_ms=")[1].split()[0]), elapsed


def boundary(path):
    # At t=0 the rotary coefficient is 4096. Exercise half-up ties
    # and the adjacent raw products on both sides of saturation.
    x = np.zeros((64, 512), dtype=np.int64)
    x[0, :128] = 1024
    x[0, 128] = 1
    w = np.zeros((768, 512), dtype=np.int64)
    for j, n in enumerate([-2049, -2048, -2047, -1, 0, 2046, 2047, 2048]):
        for offset in [-1, 0, 1]:
            row = w[3 * j + offset + 1]
            row[:128] = n
            row[0] += 64
            row[128] = offset
    # At t=1 rotate two oppositely signed dot products. This reaches
    # both asymmetric two-limb extremes with legal weights and inputs.
    c, s = np.fromfile(root / "rope", "<i8").reshape(2, 64, 64)[:, 1, 0]
    x[1, 129:] = 2047
    for j, target in [(128, -32768), (256, 32639)]:
        scale = 2047 * (c + s)
        total = (abs(target) * 2**29 + scale // 2) // scale
        whole, rest = divmod(total, 4095)
        w[j, 129 : 129 + whole] = 4095
        w[j, 129 + whole] = rest
        w[j] *= np.sign(target)
        w[j + 1] = -w[j]
    raw = x @ w.T
    rot = raw * 4096
    for j in [128, 256]:
        a, b = raw[1, j : j + 2]
        rot[1, j : j + 2] = [c * a - s * b, s * a + c * b]
    q = (rot + 2**28) >> 29
    y = q.clip(-2047, 2047)
    assert (
        q[0, :24].reshape(-1, 3)[:, 1:] == q[0, :24].reshape(-1, 3)[:, :1] + 1
    ).all()
    assert (q.min(), q.max()) == (-32768, 32639)
    print(
        f"boundary_cases=26 min={q.min()} max={q.max()} saturated={np.count_nonzero(q != y)}"
    )
    with path.open("wb") as f:
        for t in [x, w, raw, rot, q, y]:
            t.astype("<i8", copy=False).tofile(f)


with tempfile.TemporaryDirectory() as tmp:
    p, v = [Path(tmp) / s for s in ["prover", "verifier"]]
    for folder in (p, v):
        folder.mkdir()
        shutil.copyfile(
            root / ("combined" if grouped else "catalog"), folder / "catalog"
        )
        shutil.copyfile(root / "rope", folder / "rope")
    run("setup", v)
    shutil.copyfile(root / "private", p / "private")
    args = ["--batch"] if grouped else []

    def prove(*options):
        times = run("prove", p, *options)
        for name in ("proof", "statement"):
            shutil.copyfile(p / name, v / name)
        return times

    def measure(*options):
        timings = []
        for _ in range(3):
            a = prove(*options)
            b = run("verify", v, *options)
            timings.append((*a, *b))
        print(
            "medians_ms prove_online prove_wall verify_online verify_wall",
            *[round(statistics.median(v), 2) for v in zip(*timings)],
        )

    measure()
    statement = (v / "statement").read_bytes()
    unpacked = (v / "proof").read_bytes()
    if grouped:
        measure(*args)
        assert statement == (v / "statement").read_bytes()
        compact = (v / "proof").read_bytes()
        n = int.from_bytes(compact[:4], "little")
        end = 8 + n + int.from_bytes(compact[4 + n : 8 + n], "little")
        print(
            f"same_statement=true same_bit_commitment_and_sumchecks={compact[:end] == unpacked[:end]} saved={len(unpacked) - len(compact)}"
        )

    assert sorted(t.name for t in v.iterdir()) == [
        "catalog",
        "proof",
        "rope",
        "statement",
        "vk",
    ]
    proof = (v / "proof").read_bytes()
    for name, offset in [
        ("proof", -1),
        ("proof", 4 + int.from_bytes(proof[:4], "little") + 4),
        ("statement", -1),
        ("rope", 0),
    ]:
        original = (v / name).read_bytes()
        bad = bytearray(original)
        bad[offset] ^= 1
        (v / name).write_bytes(bad)
        run("verify", v, *args, reject=True)
        (v / name).write_bytes(original)
    for data in [proof[:-1], proof + b"\0"]:
        (v / "proof").write_bytes(data)
        run("verify", v, *args, reject=True)
    print("wire_changes_rejected=6")
    for fault in ["round", "clamp", "weight", "bit"]:
        prove(fault, *args)
        run("verify", v, *args, reject=True)
        print(f"recommitted_{fault}_rejected=true")
    boundary(p / "private")
    prove(*args)
    run("verify", v, *args)
    print("boundary_verified=true")

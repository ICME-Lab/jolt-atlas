"""Verify the fixed-length claim from public files alone, including row and layout boundaries."""

import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

exe, folder = (Path(x).resolve() for x in sys.argv[1:3])
env = {k: v for k, v in os.environ.items() if not k.startswith("AKITA_")}
env.update(
    AKITA_PANELS="prefix",
    AKITA_BASIS="shared",
    AKITA_ATTN="host",
    RAYON_NUM_THREADS="4",
    RUST_MIN_STACK="67108864",
)
with TemporaryDirectory() as tmp:
    d = Path(tmp)
    for file in ("request", "joint.akita", "model", "registered", "bits", "hints", "reduction", "opening"):
        shutil.copyfile(folder / file, d / file)
    p, r = struct.unpack("<II", (d / "request").read_bytes()[:8])
    assert (p, r) == (24, 1001)

    def run(**extra):
        return subprocess.run(
            [exe, "verify", "six", "request"],
            cwd=d,
            env=dict(env, **extra),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

    result = run(AKITA_CHECK_ORDER="1")
    if (
        result.returncode != 0
        or "verified fixed prefix" not in result.stdout
        or "accepted 1001" not in result.stdout
    ):
        raise RuntimeError(result.stdout)
    print(result.stdout.strip(), flush=True)
    count = 0

    def reject(name, reason="", **extra):
        global count
        result = run(**extra)
        if result.returncode != 1 or "Error: " not in result.stdout or reason not in result.stdout:
            raise RuntimeError((name, result.returncode, result.stdout))
        print("rejected", name, result.stdout.strip().splitlines()[-1], flush=True)
        count += 1

    def change(name, file, index, replace=None, reason=""):
        with (d / file).open("r+b") as f:
            offset = index if index >= 0 else (d / file).stat().st_size + index
            f.seek(offset)
            before = f.read(len(replace) if replace else 1)
            after = replace if replace else bytes([before[0] ^ 1])
            assert before != after and len(before) == len(after)
            f.seek(offset)
            f.write(after)
        reject(name, reason)
        with (d / file).open("r+b") as f:
            f.seek(offset)
            f.write(before)

    reject("complete policy", "wrong model registration", AKITA_PANELS="1024")
    change("wrong prompt length", "request", 0, struct.pack("<II", 25, 1000), "wrong fixed prefix")
    change("early stop", "request", 8 + 4 * (p + r - 2), struct.pack("<I", 151645), "early stop")
    for i in [0, p - 1, p, p + 500, p + r - 2, p + r - 1]:
        change("token " + str(i), "request", 8 + i * 4)
    for name, file, pos in [
        ("anchor", "registered", -1),
        ("plan", "joint.akita", -1),
        ("digit root", "bits", 0),
        ("last hidden row", "hints", 1023 * 2048),
        ("last winning score", "hints", -4),
        ("last panel upper pair", "reduction", -16 * (156 + 6 * 9 + 1)),
        ("final round sample", "reduction", -16 * 157),
        ("last low slab", "reduction", -16),
        ("opening tail", "opening", -1),
    ]:
        change(name, file, pos)
    print("rejected", count, "modified statements or receipts", flush=True)

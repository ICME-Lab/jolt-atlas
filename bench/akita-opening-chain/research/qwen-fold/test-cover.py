"""Run verification from the eight public inputs and alter one item at a time."""

import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

exe, source = map(lambda x: Path(x).absolute(), sys.argv[1:])
env = {k: v for k, v in os.environ.items() if not k.startswith("AKITA_")}
env.update(
    AKITA_PANELS="cover",
    AKITA_BASIS="shared",
    AKITA_ATTN="host",
    RAYON_NUM_THREADS="4",
    RUST_MIN_STACK="67108864",
)
with TemporaryDirectory() as folder:
    folder = Path(folder)
    for f in "request joint.akita model registered bits hints reduction opening".split():
        shutil.copyfile(source / f, folder / f)

    def run(**extra):
        return subprocess.run(
            [exe, "verify", "six", "request"],
            cwd=folder,
            env=dict(env, **extra),
            capture_output=True,
            text=True,
        )

    result = run(AKITA_CHECK_ORDER="1")
    if result.returncode or "accepted 1001" not in result.stdout or "certified head cover" not in result.stdout:
        raise RuntimeError(result.stdout + result.stderr)
    print(result.stdout.strip(), result.stderr.strip(), flush=True)

    def reject(name, expected="", **extra):
        r = run(**extra)
        if r.returncode != 1 or "Error: " not in r.stderr or expected not in r.stderr:
            raise RuntimeError((name, expected, r.returncode, r.stdout, r.stderr))
        print("rejected", name, r.stderr.strip().splitlines()[-1], flush=True)

    def change(name, f, offset, after=None, reason=""):
        with (folder / f).open("r+b") as d:
            d.seek(offset, 2 if offset < 0 else 0)
            start = d.tell()
            before = d.read(1 if after is None else len(after))
            if after is None:
                after = bytes([before[0] ^ 1])
            assert after != before and len(after) == len(before)
            d.seek(start)
            d.write(after)
        reject(name, reason)
        with (folder / f).open("r+b") as d:
            d.seek(start)
            d.write(before)

    reject("original prefix policy", "wrong model registration", AKITA_PANELS="prefix")
    reject("first stop policy", "wrong model registration", AKITA_PANELS="1024")
    with (folder / "hints").open("rb") as h:
        h.seek(-2002, 2)
        raw = h.read()
    assignment = list(struct.unpack("<1001H", raw))

    def replace(name, edits, reason):
        x = assignment.copy()
        for i, j in edits:
            x[i] = j
        change(name, "hints", -2002, struct.pack("<1001H", *x), reason)

    victims = [j for j, i in enumerate(assignment) if i != j]
    reps = [i for i, j in enumerate(assignment) if i == j]
    replace("invalid representative", [(0, 1001)], "point to a root")
    replace("two-cycle", [(0, 1), (1, 0)], "point to a root")
    replace("chain", [(victims[0], victims[1])], "point to a root")
    replace("all representatives", list(enumerate(range(1001))), "cover capacity")
    replace("different root", [(victims[0], next(i for i in reps if i != assignment[victims[0]]))], "")
    replace("valid but different partition", [(victims[-1], victims[-1])], "")
    change("early stop", "request", 8 + 4 * 24, struct.pack("<I", 151645), "early stop")
    change("prompt boundary", "request", 0, struct.pack("<II", 25, 1000), "wrong fixed prefix")
    change("missing last exception", "request", -4, struct.pack("<I", 151935), "winner not among input tokens")
    for f, i, name in [
        ("request", 8, "prompt token"),
        ("request", 8 + 4 * 500, "interior label"),
        ("registered", 0, "weight pin"),
        ("joint.akita", -1, "group schedule"),
        ("model", 398338, "norm group"),
        ("model", -1, "last norm group"),
        ("model", 4 * 1024, "normalization"),
        ("hints", 0, "input row"),
        ("hints", -2004, "last bridge"),
        ("bits", 0, "digit root"),
        ("reduction", 0, "embedding claim"),
        ("reduction", -16 * (132 + 54 + 1), "gate plane"),
        ("reduction", -16, "terminal value"),
        ("opening", -1, "Akita opening"),
    ]:
        change(name, f, i)
    print("completed cover mutations", flush=True)

"""Compare two serial stages to direct inference from the same IDs, model and setup.

The staged peak is the larger of two non-overlapping process footprints.
The validation directory contains only the eight public files.
"""

import csv
import os
import re
import shutil
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

metal, python, keys, root, target = [Path(x).absolute() for x in sys.argv[1:6]]
bins = sys.argv[6]
here = Path(__file__).resolve().parent
env = {k: v for k, v in os.environ.items() if not k.startswith("AKITA_")}
env.update(
    RAYON_NUM_THREADS="4",
    RUST_MIN_STACK="67108864",
    VECLIB_MAXIMUM_THREADS="4",
    OPENBLAS_NUM_THREADS="4",
    AKITA_PHASES="1",
    AKITA_BASIS="shared",
    AKITA_ATTN="metal",
)
extras = dict(
    AKITA_KEYS=str(keys),
    AKITA_RESIDENT="1",
    AKITA_PARTIALS="reuse",
    AKITA_ROW_SPLIT="7",
    AKITA_DIGIT_DEPTH="7",
    AKITA_LOW="metal",
    AKITA_GATE="metal",
    AKITA_ALGEBRA="both",
    AKITA_BINS=bins,
    AKITA_WEIGHT_FOLD="short",
    AKITA_DIGIT_FOLD="packed",
)
phases = "trace_setup trace_layer trace_pack trace_head trace load_weights commit_weights load_digits commit_digits bind inputs attention prefix_d prefix_h digits gate advance application opening write".split()


def run(cmd, cwd, job, marker, *, source=None, output=None):
    status = subprocess.run(
        ["/usr/bin/time", "-l", *cmd],
        cwd=cwd,
        env=job,
        stdin=source,
        stdout=output or subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    s = status.stderr.decode()
    s += (status.stdout or b"").decode()
    if status.returncode or marker not in s:
        raise RuntimeError(s[-2000:])
    wall = float(re.search(r"([0-9.]+) real", s)[1])
    memory = int(re.search(r"(\d+)  peak memory footprint", s)[1])
    t = Counter()
    for label, ns in re.findall(r"^phase,([^,]+),\d+,(\d+)$", s, re.M):
        t[label] += int(ns)
    return wall, memory, t


def match(a, b):
    subprocess.run(["cmp", str(a), str(b)], check=True)


with TemporaryDirectory() as tmp, target.open("w") as out:
    tmp = Path(tmp)
    w = csv.writer(out, lineterminator="\n")
    w.writerow(
        [
            "positions",
            "predictions",
            "trial",
            "slot",
            "path",
            "bins",
            "total_s",
            "peak_B",
            "packer_s",
            "packer_B",
            "prover_s",
            "prover_B",
            "verify_s",
            "verify_B",
            *[k + "_ns" for k in phases],
        ]
    )
    for n in map(int, sys.argv[7:]):
        src = root / f"p{n}"
        pub = tmp / f"v{n}"
        local = tmp / f"a{n}"
        local.mkdir()
        pub.mkdir()
        for name in ("bits", "reduction", "opening", "request", "registered", "hints", "joint.akita", "model"):
            shutil.copyfile(src / name, pub / name)
        for name in ("request", "registered", "joint.akita", "model", "matrix.akita"):
            shutil.copyfile(src / name, local / name)
        p, r = struct.unpack("<II", (pub / "request").read_bytes()[:8])
        cap = 1024 if n == 1001 else n
        assert p + r == cap + 1
        public = dict(env, AKITA_PANELS="prefix" if n == 1001 else str(n))
        job = dict(public, **extras)
        trace_args = ["--prefix"] if n == 1001 else ["--tiled"]
        for trial in range(4):
            for slot, mode in enumerate(("staged", "direct")[:: 1 if trial % 2 == 0 else -1]):
                trace, trace_peak = 0.0, 0
                if mode == "staged":
                    with (tmp / "packed").open("wb") as packed:
                        trace, trace_peak, _ = run(
                            [
                                python,
                                here / "trace.py",
                                "--stream",
                                src,
                                src / "request",
                                "--six",
                                "--panels",
                                str(cap),
                                *trace_args,
                            ],
                            src,
                            env,
                            "live ",
                            output=packed,
                        )
                    with (tmp / "packed").open("rb") as packed:
                        elapsed, peak, clock = run(
                            [metal, "stream", "six", "request"], local, job, "proof bytes ", source=packed
                        )
                    match(tmp / "packed", src / "input.bin")
                    (tmp / "packed").unlink()
                else:
                    elapsed, peak, clock = run([metal, "infer", "six", "request"], local, job, "proof bytes ")
                    if min(clock["trace_layer"], clock["trace_pack"], clock["trace_head"]) <= 0:
                        raise RuntimeError("missing trace steps")
                for f in ("hints", "bits", "reduction", "opening"):
                    match(local / f, pub / f)
                    (local / f).unlink()
                v, vm, _ = run([metal, "verify", "six", "request"], pub, public, "accepted ")
                row = [
                    cap,
                    r,
                    trial,
                    slot,
                    mode,
                    bins,
                    round(trace + elapsed, 2),
                    max(trace_peak, peak),
                    trace,
                    trace_peak,
                    elapsed,
                    peak,
                    v,
                    vm,
                ]
                w.writerow([*row, *[clock[k] for k in phases]])
                print(*row, flush=True)
                out.flush()

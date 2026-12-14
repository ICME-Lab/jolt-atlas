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
phases = "trace_setup trace_layer trace_pack trace_head head_scores head_selection head_gaps trace load_weights commit_weights load_digits commit_digits bind inputs attention prefix_d prefix_h digits gate advance application opening write inner_setup inner_ntt inner_recover digits3 gate3 attention_projection".split()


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
    for label, index, ns in re.findall(r"^phase,([^,]+),(\d+),(\d+)$", s, re.M):
        t[label] += int(ns)
        if index == "2" and label in ("digits", "gate"):
            t[label + "3"] += int(ns)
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
    lengths = sys.argv[7:]
    extended = lengths[0] == "--cover"
    grid = lengths[0] == "--grid"
    hold = lengths[0] == "--hold"
    if hold:
        optimum = lengths[1]
        if optimum not in ("h", "both", "stock", "d"):
            raise ValueError("unknown internal grid")
        lengths = lengths[2:]
    for n in map(int, lengths[1:] if grid or extended else lengths):
        src = root / f"p{n}"

        p, r = struct.unpack("<II", (src / "request").read_bytes()[:8])
        cap = 1024 if n == 1001 else n
        assert p + r == cap + 1
        detailed = extended and n == 1001
        trace_args = ["--prefix"] if n == 1001 else ["--tiled"]
        cases = {"staged": src, "direct": src}
        if detailed:
            cases.update(cover=root / "pcert", maxima=root / "pmax")
        if grid:
            if n not in (1001, 1024):
                raise ValueError("1024 positions required for inner products")
            cases = {k: root / "pmax" if n == 1001 else src for k in ("stock", "metal", "probe", "d", "h", "both")}
        if hold:
            if n not in (1001, 1024):
                raise ValueError("use a 1024-position case")
            cases = {k: root / "pmax" if n == 1001 else src for k in ("stock", "attention", "full")}
        configs = {}
        for label, path in cases.items():
            local = tmp / f"local-{n}-{label}"
            pub = tmp / f"public-{n}-{label}"
            local.mkdir()
            pub.mkdir()
            for name in (
                "bits",
                "reduction",
                "opening",
                "request",
                "registered",
                "hints",
                "joint.akita",
                "model",
            ):
                shutil.copyfile(path / name, pub / name)
            for name in ("request", "registered", "joint.akita", "model", "matrix.akita"):
                shutil.copyfile(path / name, local / name)
            for name in ("request", "registered", "matrix.akita"):
                match(src / name, local / name)
            policy = ("cover" if label in ("cover", "maxima") else "prefix") if n == 1001 else str(n)
            if (hold or grid) and n == 1001:
                policy = "cover"
            public = dict(env, AKITA_PANELS=policy)
            job = dict(public, **extras)
            if grid:
                job.update(
                    AKITA_INNER=label if label in ("stock", "metal") else "probe",
                    AKITA_GRID=label if label in ("d", "h", "both") else "stock",
                )
            if hold:
                job.update(AKITA_INNER="probe", AKITA_GRID=optimum, AKITA_HOLD=label)
            if label == "maxima" or ((grid or hold) and n == 1001):
                job.update(AKITA_HEAD_MAXIMA=str(root / "maxima.bin"))
            configs[label] = local, pub, public, job
        for trial in range(6 if grid or hold else 4):
            order = (0, 1, 5, 2, 4, 3) if grid else (0, 1, 3, 2) if detailed else (0, 1)
            if hold:
                order = (0, 1, 2) if trial < 3 else (0, 2, 1)
            for slot, index in enumerate(order):
                mode = list(cases)[(index + trial) % len(cases)]
                local, pub, public, job = configs[mode]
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
                    if public["AKITA_PANELS"] == "cover" and clock["head_gaps"] <= 0:
                        raise RuntimeError("missing head bounds")
                    if bool(clock["head_scores"]) != (mode == "cover"):
                        raise RuntimeError("unexpected head cache")
                    if min(clock["trace_layer"], clock["trace_pack"], clock["trace_head"]) <= 0:
                        raise RuntimeError("missing trace steps")
                    if hold:
                        assert (clock["attention"] > 0) == (mode == "stock")
                        assert clock["attention_projection"] > 0
                    if grid:
                        assert min(clock["digits3"], clock["gate3"]) > 0
                        assert (clock["inner_ntt"] > 0) == (mode != "stock")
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

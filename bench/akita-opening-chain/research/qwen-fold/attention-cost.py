"""End-to-end crossover. No instrumented verifier doubles as a control."""

import csv
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

metal, portable, keys, root, outfile = [Path(p).resolve() for p in sys.argv[1:6]]
env = {k: v for k, v in os.environ.items() if not k.startswith("AKITA_")}
env.update(RAYON_NUM_THREADS="4", RUST_MIN_STACK="67108864", AKITA_BASIS="shared", AKITA_PHASES="1")
fast = dict(
    AKITA_KEYS=str(keys),
    AKITA_RESIDENT="1",
    AKITA_WEIGHT_FOLD="short",
    AKITA_DIGIT_FOLD="packed",
    AKITA_PARTIALS="reuse",
    AKITA_ROW_SPLIT="7",
    AKITA_DIGIT_DEPTH="7",
    AKITA_LOW="metal",
    AKITA_GATE="metal",
)
names = [
    "load_weights",
    "commit_weights",
    "load_digits",
    "commit_digits",
    "bind",
    "inputs",
    "attention",
    "prefix_d",
    "prefix_h",
    "digits",
    "gate",
    "advance",
    "application",
    "opening",
    "write",
]


def run(exe, directory, action, mode, t, source=None):
    job = dict(env, AKITA_PANELS=("prefix" if t == 1001 else str(t)), AKITA_ATTN=mode)
    if algebra:
        job.update(AKITA_ATTN="metal", AKITA_ALGEBRA=mode)
    if bins:
        job.update(AKITA_ALGEBRA="both", AKITA_BINS=mode)
    if source:
        job.update(fast)
    result = subprocess.run(
        ["/usr/bin/time", "-l", exe, action, "six", "request"],
        stdin=source,
        cwd=directory,
        env=job,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    report = result.stdout
    ok = "proof bytes " if source else "accepted "
    if result.returncode or ok not in report:
        raise RuntimeError(report[-1600:])
    clock = Counter()
    for phase, ns in re.findall(r"^phase,([^,]+),\d+,(\d+)$", report, re.M):
        clock[phase] += int(ns)
    if algebra:
        for phase, index, ns in re.findall(r"^phase,(digits|gate),(\d+),(\d+)$", report, re.M):
            clock[phase + str(int(index) + 1)] += int(ns)
    assert clock["inputs"] >= clock["attention"] > 0
    real = re.search(r"([.\d]+) real", report)[1]
    peak = re.search(r"(\d+)  peak memory footprint", report)[1]
    return [real, peak, *[clock[k] for k in names]]


def match(x, y):
    with x.open("rb") as a, y.open("rb") as b:
        while True:
            block = a.read(1 << 20)
            assert block == b.read(1 << 20), (x, y)
            if not block:
                return


bins = sys.argv[6] == "bins"
algebra = bins or sys.argv[6] == "algebra"
methods = ["stock", "square", "chart", "both"] if algebra else ["stock", "host", "metal"]
if bins:
    methods = ["stock", "parallel", "split", "wide"]
if algebra:
    names.extend(["gate1", "gate2", "gate3", "digits3"])

with outfile.open("w") as out, TemporaryDirectory() as temp:
    w = csv.writer(out, lineterminator="\n")
    w.writerow(
        [
            "positions",
            *(["predictions"] if algebra else []),
            "trial",
            "slot",
            "implementation",
            "action",
            "wall_s",
            "peak_B",
            *[s + "_ns" for s in names],
        ]
    )
    for t in map(int, sys.argv[7 if algebra else 6 :]):
        source = root / f"p{t}"
        public = Path(temp) / f"val{t}"
        public.mkdir()
        for f in ("bits", "reduction", "opening", "hints", "request", "model", "registered", "joint.akita"):
            shutil.copyfile(source / f, public / f)
        for trial in range(len(methods)):
            for slot, mode in enumerate(methods[trial:] + methods[:trial]):
                with (source / "input.bin").open("rb") as packed:
                    proof = run(metal, source, "stream", mode, t, packed)
                for f in ("bits", "reduction", "opening", "hints"):
                    match(source / f, public / f)
                verified = run(metal if algebra or mode == "metal" else portable, public, "verify", mode, t)
                for action, stats in (("prove", proof), ("verify", verified)):
                    case = [1024 if t == 1001 else t]
                    if algebra:
                        case.append(int.from_bytes((public / "request").read_bytes()[4:8], "little"))
                    w.writerow([*case, trial, slot, mode, action, *stats])
                out.flush()
                print(t, trial, slot, mode, proof[:2], verified[:2], flush=True)

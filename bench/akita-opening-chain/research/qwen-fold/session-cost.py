"""Cold and persistent runs of the same single-request prover.

Use one process and one fresh public directory per verification. All
session costs include the synchronous final file writes and release of
the previous witness. The process footprint and time are repeated per
row. They apply to the entire session, never to a particular item.
"""

import csv
import hashlib
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

exe, root, result = (Path(x).absolute() for x in sys.argv[1:4])
panel = sys.argv[4]
grid = sys.argv[5]
assert panel in ("54", "next")
base = root / ("p" + panel)
keys = root / "keys"
public = {k: v for k, v in os.environ.items() if not k.startswith("AKITA_")}
public.update(
    RAYON_NUM_THREADS="4",
    RUST_MIN_STACK="67108864",
    OPENBLAS_NUM_THREADS="4",
    VECLIB_MAXIMUM_THREADS="4",
    AKITA_PANELS=panel,
    AKITA_BASIS="shared",
    AKITA_ATTN="metal",
)
env = dict(
    public,
    AKITA_PHASES="1",
    AKITA_KEYS=str(keys),
    AKITA_RESIDENT="1",
    AKITA_PARTIALS="reuse",
    AKITA_ROW_SPLIT="7",
    AKITA_DIGIT_DEPTH="7",
    AKITA_LOW="metal",
    AKITA_GATE="metal",
    AKITA_ALGEBRA="both",
    AKITA_BINS="wide",
    AKITA_WEIGHT_FOLD="short",
    AKITA_DIGIT_FOLD="packed",
    AKITA_INNER="probe" if panel == "next" else "stock",
    AKITA_GRID=grid,
)
fixed = ["registered", "model", "joint.akita"]
packet = ["hints", "bits", "reduction", "opening"]
steps = "request trace commit_digits bind application claims opening write".split()
known = {}
if panel == "next":
    with (result / "next-input.csv").open() as f:
        known = {row["case"]: row for row in csv.DictReader(f)}
    controls = ["prefix", "stop", "wiki00", "wiki23"]
    warm = [["prefix", "stop", *[f"wiki{i:02}" for i in range(24)], "stop", "prefix", "wiki23", "wiki00"]]
    inputs = {name: base / name for name in known}
else:
    inputs = {name: root / src for name, src in [("jp", "p54-jp"), ("en", "p54-en"), ("long", "p54")]}
    controls = list(inputs)
    warm = [controls * 3, list(reversed(controls)) * 3]


def execute(cmd, work, job, marker, count):
    p = subprocess.run(
        ["/usr/bin/time", "-l", exe, *cmd],
        cwd=work,
        env=job,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    s = p.stdout
    if p.returncode or s.count(marker) != count:
        raise RuntimeError((cmd[:3], p.returncode, s[-1600:]))
    return s, float(re.search(r"([0-9.]+) real", s)[1]), int(re.search(r"(\d+)  peak memory footprint", s)[1])


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


seen = {}
for k, src in inputs.items():
    if known:
        assert sha(src / "request") == known[k]["request_sha256"]
    else:
        for file in fixed + ["matrix.akita"]:
            assert (base / file).read_bytes() == (src / file).read_bytes()
        seen[k] = [sha(src / f) for f in packet]
with (result / f"session-{panel}.csv").open("w") as out:
    table = csv.writer(out, lineterminator="\n")
    table.writerow([
        "session", "slot", "case", "positions", "predictions", "grid", "process_s", "process_B",
        "setup_ns", "load_weights_ns", "commit_weights_ns", "job_ns", *[k + "_ns" for k in steps],
        "core_B", "hints_B", "verify_s", "verify_B", *[f + "_sha256" for f in packet],
    ])
    for session, names in enumerate([[x] for x in controls] + warm):
        with TemporaryDirectory(dir=root) as tmp:
            work = Path(tmp)
            cases = [work / str(i) for i in range(len(names))]
            for name, folder in zip(names, cases, strict=True):
                folder.mkdir()
                for f in fixed:
                    shutil.copyfile(base / f, folder / f)
                shutil.copyfile(inputs[name] / "request", folder / "request")
            first = cases[0]
            shutil.copyfile(base / "matrix.akita", first / "matrix.akita")
            print("session", session, *names, flush=True)
            s, time, memory = execute(
                ["infer", "six", "request", *cases[1:]], first, env, "proof bytes ", len(names)
            )
            (first / "matrix.akita").unlink()
            intervals = {}
            for key, slot, value in re.findall(r"^phase,([^,]+),(\d+),(\d+)$", s, re.M):
                if key in steps + ["setup", "load_weights", "commit_weights"]:
                    k = key, int(slot)
                    assert k not in intervals
                    intervals[k] = int(value)
            assert len(intervals) == 3 + len(names) * len(steps)
            prep = [intervals[k, 0] for k in ["setup", "load_weights", "commit_weights"]]
            if known:
                assert re.findall(r"^next logits ([0-9a-f]{64})$", s, re.M) == [
                    known[n]["scores_sha3_256"] for n in names
                ]
            assert s.count("GPU digit Fold calls 1 ") == s.count("GPU weight Fold calls 1 ") == len(names)
            for slot, (name, folder) in enumerate(zip(names, cases, strict=True)):
                assert sorted(p.name for p in folder.iterdir()) == sorted(fixed + packet + ["request"])
                request = (folder / "request").read_bytes()
                assert request == (inputs[name] / "request").read_bytes()
                p, r = struct.unpack("<II", request[:8])
                t = [intervals[step, slot] for step in steps]
                hashes = [sha(folder / f) for f in packet]
                assert hashes == seen.setdefault(name, hashes)
                if known and not (inputs[name] / "bits").exists():
                    for f in packet:
                        shutil.copyfile(folder / f, inputs[name] / f)
                else:
                    for f in packet:
                        subprocess.run(["cmp", folder / f, inputs[name] / f], check=True)
                core = sum((folder / f).stat().st_size for f in packet[1:])
                size = (folder / "hints").stat().st_size
                _, v, vm = execute(["verify", "six", "request"], folder, public, "accepted ", 1)
                row = [session, slot, name, p+r-1, r, grid, time, memory, *prep, sum(t), *t, core, size, v, vm]
                table.writerow([*row, *hashes])
                out.flush()
                print(session, slot, name, "process", time, memory, "item", sum(t)/1e9, "verify", v, vm, flush=True)
                shutil.rmtree(folder)

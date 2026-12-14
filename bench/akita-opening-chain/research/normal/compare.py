"""Compare two encodings of exactly the same Q10 traces, in fresh processes."""
import csv
import hashlib
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "attention"))
from measure import tensor

exe, root, work, results = (Path(p).resolve() for p in sys.argv[1:5])
panels = {"p54": "54", "p54-jp": "54", "p216": "216", "p1024": "1024",
          "wiki00": "next", "pmax": "cover", "p1001": "prefix"}
fixed = ["registered", "model", "joint.akita"]
packet = ["hints", "bits", "reduction", "opening", "state", "products", "state-opening"]
env = {k: v for k, v in os.environ.items() if not k.startswith("AKITA_")}
env.update(RAYON_NUM_THREADS="4", RUST_MIN_STACK="67108864", AKITA_PHASES="1",
           AKITA_BASIS="shared", AKITA_ATTN="metal")
phases = "request trace commit_digits bind application claims opening write".split()


def copy(src, dst, names):
    for name in names:
        shutil.copyfile(src / name, dst / name)


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def reduced(data, t):
    k = t * 1024
    s = np.memmap(data, mode="r", dtype="<i2")
    h = hashlib.sha256(s[:k])
    s = s[k:]
    for _ in range(28):
        for j in range(6):
            _, rest, _ = tensor(s, k)
            if j < 4:
                h.update(s[:len(s) - len(rest)])
            s = rest
    h.update(s)
    return h.hexdigest()


def run(cmd, directory, settings, out):
    with out.open("w") as log:
        res = subprocess.run(["/usr/bin/time", "-l", exe, cmd, "six", "request"],
                             cwd=directory, env=settings, stdout=log, stderr=subprocess.STDOUT)
    s = out.read_text()
    if res.returncode:
        raise RuntimeError((out, res.returncode, s[-1500:]))
    return s, float(re.search(r"([0-9.]+) real", s)[1]), int(re.search(r"(\d+)  peak memory footprint", s)[1])


def values(s, pattern, n):
    m = re.search(pattern, s)
    return [int(v) for v in m.groups()] if m else [0] * n


def one(name, panel, mode, t, r, base, src):
    n = {"54": 16, "216": 18}.get(panel, 20)
    plan = f"state-{n}.akita"
    state = [plan] if mode else []
    files = packet if mode else packet[:4]
    place = work / f"{name}-{mode}"
    private, public = place / "prover", place / "public"
    for p in (private, public):
        p.mkdir(exist_ok=True, parents=True)
        assert not any(p.iterdir()), p
    copy(base, private, fixed + ["matrix.akita"])
    copy(src, private, ["request"])
    copy(work / "keys", private, state)
    for w in (root / "p54").glob("w??.i16"):
        (private / w.name).symlink_to(w)
    check = dict(env, AKITA_STATE=str(mode), AKITA_PANELS=panel)
    prove = dict(check, AKITA_RESIDENT="1", AKITA_KEYS=str(root / "keys"),
                 AKITA_PARTIALS="reuse", AKITA_ROW_SPLIT="7", AKITA_DIGIT_DEPTH="7",
                 AKITA_LOW="metal", AKITA_GATE="metal", AKITA_ALGEBRA="both",
                 AKITA_BINS="wide", AKITA_WEIGHT_FOLD="short", AKITA_DIGIT_FOLD="packed",
                 AKITA_INNER="probe" if n == 20 else "stock", AKITA_GRID="both", AKITA_HOLD="full")
    if panel == "cover":
        prove.update(AKITA_HEAD_MAXIMA=str(root / "maxima.bin"))
    s, ptime, pp = run("infer", private, prove, place / "infer.log")
    copy(private, public, fixed + state + ["request"])
    for f in files:
        (private / f).rename(public / f)
    assert all(p.is_file() and not p.is_symlink() for p in public.iterdir())
    v, vtime, vp = run("verify", public, check, place / "verify.log")
    assert f"accepted {r} greedy prediction(s), 28 layers, 151936 candidates each" in v
    assert ("plus one residual group" in v) == bool(mode)
    sizes = [(public / f).stat().st_size if f in files else 0 for f in packet]
    assert sum(sizes) == int(re.search(r"proof bytes (\d+)", s)[1])
    timing = {k: int(ns) for k, ns in re.findall(r"^phase,(\w+),0,(\d+)$", s, re.M)}
    ns = [timing[k] for k in phases]
    stage = values(s, r"state prepare (\d+) commit (\d+)", 2)
    stage += values(s, r"state trees (\d+) sumcheck (\d+)", 2)
    stage += values(s, r"state opening (\d+)", 1)
    stage += values(v, r"state trees (\d+) sumcheck (\d+)", 2)
    assert all(bool(x) == bool(mode) for x in stage)
    attn = sum(map(int, re.findall(r"^phase,attention,\d+,(\d+)$", v, re.M)))
    assert attn > 0
    assert digest(public / "bits") == digest(src / "bits")
    if mode:
        assert digest(public / "hints") == reduced(src / "hints", t)
    else:
        for f in files:
            assert digest(public / f) == digest(src / f), (name, f)
    print(name, panel, mode, sum(sizes), ptime, sum(ns) / 1e9, pp, vtime, vp, flush=True)
    return [name, panel, mode, t, r, sum(sizes), *sizes, ptime, sum(ns), pp, vtime, vp, attn,
            *ns, *stage, *[digest(public / f) if (public / f).exists() else "" for f in ["request", *packet]]]


names = sys.argv[5:] or list(panels)
with (results / "compare.csv").open("x") as out:
    table = csv.writer(out, lineterminator="\n")
    table.writerow(["case", "panel", "state", "T", "R", "packet_B", *[k + "_B" for k in packet],
                    "prover_s", "online_ns", "prover_peak_B", "verifier_s", "verifier_peak_B", "attention_ns",
                    *[k + "_ns" for k in phases],
                    "prepare_ns", "state_commit_ns", "product_ns", "forms_ns", "state_open_ns",
                    "check_product_ns", "check_forms_ns", *[k + "_sha256" for k in ["request", *packet]]])
    for name in names:
        panel = panels[name]
        base = root / ("pnext" if panel == "next" else name)
        src = base / name if panel == "next" else base
        p, r = struct.unpack_from("<II", (src / "request").read_bytes())
        t = p + r - 1
        for mode in (0, 1):
            row = one(name, panel, mode, t, r, base, src)
            table.writerow(row)
            out.flush()

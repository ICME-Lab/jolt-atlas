"""Generate full Q10 requests, verify without weights, compare exact public encodings.

Use the I0147 command and output schema for the common stages. Request files,
the registration and the trace digit commitments must match the original run.
"""
from pathlib import Path
import csv
import os
import re
import shutil
import struct
import subprocess
import sys
import hashlib

exe, root, work, out = (Path(p).resolve() for p in sys.argv[1:5])
variant = sys.argv[5] if sys.argv[5:6] in (["interval"], ["weighted"], ["linked"], ["grouped"], ["rows"], ["selected"], ["counts"], ["slots"], ["packed"], ["reciprocals"], ["batched"], ["single"], ["late"], ["lateall"], ["joined"], ["split"], ["wide"], ["wideall"], ["linear"], ["linearall"], ["cut"], ["cutall"], ["window"], ["windowall"], ["compact"], ["compactall"], ["stage"], ["stageall"], ["scores"], ["scoresall"], ["paired"], ["chunked"]) else "1"
joint = variant in ("batched","single","late","lateall","joined","split","wide","wideall","linear","linearall","cut","cutall","window","windowall","compact","compactall","stage","stageall","scores","scoresall","paired","chunked")
names = sys.argv[6:] if variant != "1" else sys.argv[5:]
env = {k: v for k, v in os.environ.items() if not k.startswith("AKITA_")}
env.update(RAYON_NUM_THREADS="4", RUST_MIN_STACK="67108864", AKITA_PHASES="1",
           AKITA_STATE="1", AKITA_QA=variant, AKITA_BASIS="shared")
fixed = ["registered", "model", "joint.akita"]
packet = "hints bits reduction opening state products state-opening qa qa-products qa-opening".split()
if joint:
    packet.remove("qa-opening")
if variant in ("single","lateall","joined","wideall","linearall","cutall","windowall","compactall","stageall","scoresall"):
    packet.remove("opening")
phases = "request trace commit_digits bind application claims opening write".split()
ref = Path(__file__).resolve().parents[2] / "results/normal/compare.csv"
control = {row["case"]: row for row in csv.DictReader(ref.open()) if row["state"] == "1"}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(where, cmd, settings):
    output = where.parent / (cmd + ".log")
    with output.open("w") as log:
        p = subprocess.run(["/usr/bin/time", "-l", exe, cmd, "six", "request"],
                           env=settings, cwd=where, stdout=log, stderr=subprocess.STDOUT)
    s = output.read_text()
    if p.returncode:
        raise RuntimeError((output, p.returncode, s[-1800:]))
    return s, float(re.search(r"([0-9.]+) real", s)[1]), int(re.search(r"(\d+)  peak memory footprint", s)[1])


def stats(s, regex):
    return [int(x) for x in re.search(regex, s).groups()]


def trial(name, folder):
    row = control.get(name, {"panel":"next", "T":"1024", "R":"1", "packet_B":""})
    panel = row["panel"]
    t, r = int(row["T"]), int(row["R"])
    h = {"54": 64, "216": 256}.get(panel, 1024)
    n = (h*1024).bit_length()-1
    if variant == "linked" and panel == "cover":
        raise ValueError("the representative cover uses individual embedding rows")
    base = root / ("pnext" if panel == "next" else name)
    src = base / name if panel == "next" else base
    a, b = folder / "prover", folder / "public"
    for d in (a, b):
        d.mkdir(exist_ok=False, parents=True)
    for f in fixed + ["matrix.akita"]:
        shutil.copyfile(base / f, a / f)
    shutil.copyfile(src / "request", a / "request")
    for w in (root / "p54").glob("w??.i16"):
        (a / w.name).symlink_to(w)
    plans = [f"state-{n}.akita", f"qa-{n-1}.akita"]
    if joint:
        plans.pop()
    for f in plans:
        key = {"single":f"all-{panel}-{n}.akita", "late":f"late-{n}.akita", "split":f"late-{n}.akita", "wide":f"late-{n}.akita", "cut":f"late-{n}.akita", "cutall":f"late-{panel}-{n}.akita", "window":f"window-{n}.akita", "windowall":f"window-{panel}-{n}.akita", "compact":f"window-{n}.akita", "compactall":f"window-{panel}-{n}.akita", "stage":f"window-{n}.akita", "stageall":f"window-{panel}-{n}.akita", "scores":f"window-{n}.akita", "scoresall":f"window-{panel}-{n}.akita", "linear":f"late-{n}.akita", "linearall":f"late-{panel}-{n}.akita", "paired":f"paired-{n}.akita", "chunked":("chunked-20.akita" if n==20 else f"paired-{n}.akita"), "wideall":f"late-{panel}-{n}.akita",
               "lateall":f"late-{panel}-{n}.akita","joined":f"late-{panel}-{n}.akita"}.get(variant,f)
        shutil.copyfile(work / "keys" / key, a / f)
    for flag in ("AKITA_TREE_EDGE","AKITA_TREE_SUFFIX","AKITA_SHIFT_WORK","AKITA_COVER","AKITA_SPLIT"):
        if flag in os.environ:
            env[flag]=os.environ[flag]
    check = dict(env, AKITA_PANELS=panel, AKITA_ATTN="host")
    prove = dict(check, AKITA_RESIDENT="1", AKITA_KEYS=str(root / "keys"),
                 AKITA_PARTIALS="reuse", AKITA_ROW_SPLIT="7", AKITA_DIGIT_DEPTH="7",
                 AKITA_LOW="metal", AKITA_GATE="metal", AKITA_ALGEBRA="both",
                 AKITA_BINS="wide", AKITA_WEIGHT_FOLD="short", AKITA_DIGIT_FOLD="packed",
                 AKITA_INNER="probe" if n == 20 else "stock", AKITA_GRID="both",
                 AKITA_HOLD=os.environ.get("AKITA_HOLD", "full"), AKITA_ATTN="metal")
    if variant in ("wide","wideall","linear","linearall","cut","cutall","window","windowall","compact","compactall","stage","stageall","scores","scoresall","paired","chunked"):
        prove["AKITA_PAIR_LEVEL"]=os.environ.get("AKITA_PAIR_LEVEL","resume")
    for flag in ("AKITA_GAP_EXAMPLE","AKITA_SLACK_EXAMPLE","AKITA_STAGE_LEVEL","AKITA_COUNT_EXAMPLE","AKITA_TWIN_RESTORE","AKITA_TREE_MEMORY"):
        if flag in os.environ:
            prove[flag]=os.environ[flag]
    if panel == "cover":
        if "AKITA_TRACE_DUMP" in os.environ:
            prove["AKITA_TRACE_DUMP"]=os.environ["AKITA_TRACE_DUMP"]
        prove.update(AKITA_HEAD_MAXIMA=str(root / "maxima.bin"))
    s, ptime, pp = run(a, "infer", prove)
    for f in fixed + ["request"] + plans + packet:
        shutil.copyfile(a / f, b / f)
    assert all(f.is_file() and not f.is_symlink() for f in b.iterdir())
    v, vtime, vp = run(b, "verify", check)
    assert f"accepted {r} greedy prediction(s), 28 layers, 151936 candidates each" in v
    assert "verified 448 attention heads at one Akita point" in v and "verified 57 normalized" in v
    assert "phase,attention," not in v
    sizes = [(b / f).stat().st_size for f in packet]
    assert sum(sizes) == int(re.search(r"proof bytes (\d+)", s)[1])
    folded=check.get("AKITA_COVER")=="folded"
    for key in (("request",) if folded else ("request", "bits")):
        assert sha(b / key) == sha(src / key)
        if name in control:
            assert sha(b / key) == row[key + "_sha256"]
    prompt, answer = struct.unpack_from("<II", (b / "request").read_bytes())
    assert prompt + answer - 1 == t and answer == r
    count = 2*t*1024
    tail = (2 if panel == "cover" else 4)*r
    with (src / "hints").open("rb") as original:
        data = b"" if variant in ("linked", "grouped", "rows", "selected", "counts", "slots", "packed", "reciprocals", "batched", "single", "late","lateall","joined","split","wide","wideall","linear","linearall","cut","cutall","window","windowall","compact","compactall","stage","stageall","scores","scoresall","paired","chunked") and panel != "cover" else original.read(count)
        original.seek(-tail, 2)
        hints=(b/"hints").read_bytes()
        if folded:
            assert name=="pmax" and panel=="cover" and hints[:tail]==original.read()
            with (root/"p1001"/"hints").open("rb") as exact:
                exact.seek(-4*r,2)
                assert hints[tail:tail+4*r]==exact.read()
        else:
            assert data + original.read() == hints
    timing = {k: int(ns) for k, ns in re.findall(r"^phase,(\w+),0,(\d+)$", s, re.M)}
    timing = [timing[k] for k in phases]
    chain = r"qa ranges (\d+) gap (\d+) fractions (\d+) reads (\d+) bins (\d+)"
    extra = stats(s, r"qa prepare (\d+) commit (\d+)") + stats(s, chain)
    extra += stats(s, r"qa opening (\d+)") + stats(v, chain)
    print(name, t, r, row["packet_B"], sum(sizes), ptime, pp, vtime, vp, flush=True)
    return [name, panel, t, r, row["packet_B"], sum(sizes), *sizes, ptime, sum(timing), pp,
            vtime, vp, *timing, *extra, *[sha(b / k) for k in ["request", *packet]]]


out.mkdir(exist_ok=True, parents=True)
with (out / "compare.csv").open("x") as stream:
    tab = csv.writer(stream, lineterminator="\n")
    tab.writerow(["case", "panel", "T", "R", "residual_B", "packet_B", *[k + "_B" for k in packet],
                  "prover_s", "online_ns", "prover_peak_B", "verifier_s", "verifier_peak_B",
                  *[k + "_ns" for k in phases],
                  "qa_prepare_ns", "qa_commit_ns", "qa_ranges_ns", "qa_gap_ns", "qa_fractions_ns",
                  "qa_reads_ns", "nonempty_bins", "qa_open_ns", "check_ranges_ns", "check_gap_ns",
                  "check_fractions_ns", "check_reads_ns", "checked_bins",
                  *[k + "_sha256" for k in ["request", *packet]]])
    for case in names or list(control):
        tab.writerow(trial(case, work / case))
        stream.flush()

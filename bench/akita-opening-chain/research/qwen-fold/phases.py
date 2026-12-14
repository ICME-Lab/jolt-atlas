"""Capture host intervals for two new proofs per cold process on Apple silicon."""
import csv
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

gpu, keys, dest, jp, en, jp6, en6 = [Path(x).resolve() for x in sys.argv[1:]]
modes = {"columns": (jp, en), "six": (jp6, en6)}
dest.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(dir=keys.parent) as tmp, (dest / "phases.csv").open("w") as f, (
    dest / "rounds.csv"
).open("w") as g:
    summary = csv.writer(f, lineterminator="\n")
    rounds = csv.writer(g, lineterminator="\n")
    names = ["load_digits", "commit_digits", "bind", "application", "claims", "opening", "write"]
    nested = ["inputs", "prefix_d", "prefix_h", "digits", "weights", "gate", "advance", "terminal"]
    summary.writerow(["device", "layout", "trial", "order", "input", "rss_bytes", "peak_bytes", "setup_ms",
                      "load_weights_ms", "commit_weights_ms"] + [s+"_ms" for s in names + nested] +
                     ["request_ms", "projection_gpu_ms", "weight_gpu_ms", "digit_gpu_ms"])
    rounds.writerow(["layout", "trial", "input", "round", "digits_ns", "weights_ns", "gate_ns", "advance_ns"])
    for trial in range(3):
        for order, name in enumerate(list(modes)[::(-1)**trial]):
            work = []
            for i, ref in enumerate(modes[name]):
                d = Path(tmp) / f"{name}-{trial}-{i}"
                work.append(d)
                d.mkdir()
                for file in ["request", "model", "registered", "matrix.akita", "joint.akita", "hints"]:
                    shutil.copyfile(ref / file, d / file)
                os.link(ref / "digits.i8", d / "digits.i8")
            env = dict(os.environ, AKITA_KEYS=str(keys), AKITA_RESIDENT="1", AKITA_PARTIALS="reuse",
                       AKITA_WEIGHT_FOLD="short", AKITA_DIGIT_FOLD="packed", AKITA_ROW_SPLIT="7",
                       AKITA_DIGIT_DEPTH="7", RAYON_NUM_THREADS="4", RUST_MIN_STACK="67108864", AKITA_PHASES="1")
            run = subprocess.run(["/usr/bin/time", "-l", gpu, "prove", name, "request", work[1]],
                                 cwd=work[0], env=env, check=False, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True)
            if run.returncode:
                raise RuntimeError(run.stdout)
            for ref, d in zip(modes[name], work):
                for file in ["bits", "opening", "reduction", "hints"]:
                    assert (ref / file).read_bytes() == (d / file).read_bytes(), (name, file)
            txt = run.stdout
            mem = [int(re.search(r"(\d+)\s+" + s, txt)[1]) for s in
                   ["maximum resident set size", "peak memory footprint"]]
            projection = re.findall(r"shared Metal row projection (.+?) active .+? GPU ms ([\d.]+)", txt)
            w = re.findall(r"^sparse,[^,]+,[^,]+,[^,]+,short,([\d.]+)$", txt, re.M)
            d = re.findall(r"^digit-fold,.+?,packed,([\d.]+)$", txt, re.M)
            times = {}
            for event, idx, ns in re.findall(r"^phase,(\w+),(\d+),(\d+)$", txt, re.M):
                times.setdefault(event, []).append((int(idx), int(ns)))
            assert len(w) == len(d) == len(projection) == 2, txt
            for i, language in enumerate(["jp", "en"]):
                fixed = [times[k][0][1] if i == 0 else 0 for k in ["setup", "load_weights", "commit_weights"]]
                main = [times[k][i][1] for k in names]
                assert all(times[k][i][0] == i for k in names)
                for j in range(24):
                    cell = [times[k][i*24+j] for k in nested[3:7]]
                    assert all(idx == j for idx, t in cell)
                    rounds.writerow([name, trial, language, j+1] + [t for idx,t in cell])
                sub = []
                for key in nested:
                    n = 24 if key in nested[3:7] else 1
                    assert len(times[key]) == 2*n
                    sub.append(sum(t for _,t in times[key][i*n:i*n+n]))
                assert 0 <= main[3] - sum(sub) < 100_000_000
                device, ms = projection[i]
                summary.writerow([device, name, trial, order, language, *mem] +
                                 [f"{t/1e6:.6f}" for t in fixed + main + sub + [sum(main)]] +
                                 [ms, w[i], d[i]])
                print(trial, name, language, *mem, round(sum(main)/1e6, 2), flush=True)
            f.flush()
            g.flush()

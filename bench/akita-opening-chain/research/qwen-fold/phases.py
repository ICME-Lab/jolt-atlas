"""Capture host intervals for two new proofs per cold process on Apple silicon."""
import csv
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

gpu, keys, dest, *paths = [Path(x).resolve() for x in sys.argv[1:]]
profile_basis = os.environ.get("AKITA_PROFILE_BASIS") == "1" and len(paths) == 2
profile_gate = os.environ.get("AKITA_PROFILE_GATE") == "1" and len(paths) == 2
if profile_basis or profile_gate:
    variants = ["stock", "quadratic", "shared"] if profile_basis else ["stock", "field", "metal"]
    modes = dict.fromkeys(variants, paths)
    sequence = [variants[i:] + variants[:i] for i in range(3)]
    if profile_basis:
        sequence.extend(q[::-1] for q in sequence[:])
elif len(paths) == 4:
    modes = {"columns": paths[:2], "six": paths[2:]}
    sequence = [("columns","six"), ("six","columns"), ("columns","six")]
elif len(paths) == 2:
    variants = ["stock", "project", "direct", "metal"]
    modes = dict.fromkeys(variants, paths)
    sequence = [[variants[(i+j) % 4] for j in (0, 1, 3, 2)] for i in range(4)]
else:
    raise SystemExit("expected two input directories or two reference pairs")
dest.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(dir=keys.parent) as tmp, (dest / "phases.csv").open("w") as f, (
    dest / "rounds.csv"
).open("w") as g, (dest / "grids.csv").open("w") as h:
    grids = csv.writer(h, lineterminator="\n")
    grids.writerow(["layout", "trial", "input", "round"] +
                   (["depth", "centered"] if profile_gate or profile_basis else ["slab", "depth", "grouped"]) + ["gpu_ms"])
    summary = csv.writer(f, lineterminator="\n")
    rounds = csv.writer(g, lineterminator="\n")
    names = ["load_digits", "commit_digits", "bind", "application", "claims", "opening", "write"]
    nested = ["inputs", "prefix_d", "prefix_h", "digits", "weights", "gate", "advance", "terminal"]
    summary.writerow(["device", "layout", "trial", "order", "input", "rss_bytes", "peak_bytes", "setup_ms",
                      "load_weights_ms", "commit_weights_ms"] + [s+"_ms" for s in names + nested] +
                     ["request_ms", "projection_gpu_ms", "weight_gpu_ms", "digit_gpu_ms"])
    rounds.writerow(["layout", "trial", "input", "round", "digits_ns", "weights_ns", "gate_ns", "advance_ns"])
    for trial, plan in enumerate(sequence):
        for order, name in enumerate(plan):
            layout = "six" if len(paths)==2 else name
            basis = name if profile_basis else "stock"
            low = "metal" if profile_basis or profile_gate else (name if len(paths)==2 else "stock")
            gate = "metal" if profile_basis else (name if profile_gate else "stock")
            work = []
            for i, ref in enumerate(modes[name]):
                d = Path(tmp) / f"{name}-{trial}-{i}"
                work.append(d)
                d.mkdir()
                for file in ["request", "model", "registered", "matrix.akita", "joint.akita", "hints"]:
                    shutil.copyfile(ref / file, d / file)
                os.link(ref / "digits.i8", d / "digits.i8")
            env = dict(os.environ, AKITA_LOW=low, AKITA_GATE=gate, AKITA_BASIS=basis, AKITA_KEYS=str(keys), AKITA_RESIDENT="1", AKITA_PARTIALS="reuse",
                       AKITA_WEIGHT_FOLD="short", AKITA_DIGIT_FOLD="packed", AKITA_ROW_SPLIT="7",
                       AKITA_DIGIT_DEPTH="7", RAYON_NUM_THREADS="4", RUST_MIN_STACK="67108864", AKITA_PHASES="1")
            run = subprocess.run(["/usr/bin/time", "-l", gpu, "prove", layout, "request", work[1]],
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
            grid = re.findall(r"^grid,[^,]+,(\d+),(\d+),(\d+),([\d.]+)$",txt,re.M)
            assert len(grid) == (48 if low in ("direct","metal") else 0)
            assert txt.count("shared inputs 114 edges ") == (2 if basis == "shared" else 0)
            if low != "stock":
                assert txt.count("low projections 3 tables 3 check false")==2
            for ix,(r,depth,grouped,ms) in enumerate(grid):
                assert int(r)==3+ix%24//3 and int(grouped)==int(low=="metal" and r=="3")
                if not (profile_gate or profile_basis):
                    grids.writerow([name, trial, "jp" if ix<24 else "en", r, ix%3, depth, grouped, ms])
            hg = re.findall(r"^gategrid,[^,]+,(\d+),(\d+),(\d+),([\d.]+)$",txt,re.M)
            assert len(hg) == (0 if gate == "stock" else 20)
            for ix,(r,depth,small,ms) in enumerate(hg):
                assert int(r)==1+ix%10 and int(small)==int(gate=="metal" and r=="1")
                grids.writerow([name, trial, "jp" if ix<10 else "en", r, depth, small, ms])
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

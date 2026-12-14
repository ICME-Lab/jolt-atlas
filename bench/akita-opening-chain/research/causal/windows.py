"""Reconcile the cost of both three-round windows with the end-to-end phase records."""
import csv
import re
import sys
from pathlib import Path

work, out = map(Path, sys.argv[1:3])
with (out / "paired.csv").open() as f:
    times = {(r["case"], r["stage"]): r for r in csv.DictReader(f)}
with (out / "compare.csv").open() as f:
    cases = {r["case"]: r for r in csv.DictReader(f)}
with (out / "windows.csv").open("x") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(("case height gram_products weighted_products old_state_B new_state_B old_qk_B new_qk_B "
                "old_forms_ns new_forms_ns state_window_ns state_reload_ns "
                "old_reads_ns new_reads_ns qa_window_ns qa_third_ns old_s new_s old_peak_B new_peak_B").split())
    for name, r in cases.items():
        t = {"54": 64, "216": 256}.get(r["panel"], 1024)
        a, b = (times[name, v] for v in ("before", "after"))
        for p in a, b:
            assert p["files"] == "16" and p["bytes"] == r["packet_B"]
        log = (work / name / "infer.log").read_text()
        [(sp, sr)] = re.findall(r"^state window (\d+) reload (\d+)$", log, re.M)
        [qp] = re.findall(r"^qa window (\d+)$", log, re.M)
        [qr] = re.findall(r"^qa third (\d+)$", log, re.M)
        assert 0 < int(sp) + int(sr) < int(b["state_forms_ns"])
        assert 0 < int(qp) + int(qr) < int(b["qa_reads_ns"])
        sb, qa = 57*3*t*1024*16, 28*24*t*128*16
        w.writerow([name, t, (57*128 + 28*24*16)*t*36, (57 + 28*24)*t*36*2,
                    sb//2, sb//8, qa//(8 if t==1024 else 2), qa//8,
                    a["state_forms_ns"], b["state_forms_ns"], sp, sr,
                    a["qa_reads_ns"], b["qa_reads_ns"], qp, qr,
                    a["wall_s"], b["wall_s"], a["peak_B"], b["peak_B"]])

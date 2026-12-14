"""Reconcile both quotient passes, full read time and logical array sizes."""
from pathlib import Path
import csv
import re
import sys

work, out = (Path(a) for a in sys.argv[1:3])
with (out / "compare.csv").open() as f:
    cases = {r["case"]: r for r in csv.DictReader(f)}
with (out / "paired.csv").open() as f:
    times = {(r["case"], r["stage"]): r for r in csv.DictReader(f)}
with (out / "reads.csv").open("x") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(("case height planes old_pairs new_pairs old_raw_B new_raw_B old_folded_B "
                     "new_projected_B late_weights_B old_reads_ns new_reads_ns project_ns "
                     "revisit_ns remainder_ns old_wall_s new_wall_s old_peak_B new_peak_B").split())
    for name, row in cases.items():
        t = {"54": 64, "216": 256}.get(row["panel"], 1024)
        planes = t // 16
        n = t * 128
        depth = 3 if t == 1024 else 1
        a, b = (times[name, v] for v in ("before", "after"))
        for p in a, b:
            assert p["files"] == "16" and p["bytes"] == row["packet_B"]
        old, new = (int(p["qa_reads_ns"]) for p in (a, b))
        assert new == int(row["qa_reads_ns"])
        log = (work / name / "infer.log").read_text()
        [(early, late)] = re.findall(r"^qa planes (\d+) revisit (\d+)$", log, re.M)
        rest = new - int(early) - int(late)
        assert 0 < rest < new
        # Each active plane visits a geometric series of adjacent pairs.
        # The previous code recomputed the first 'depth' prefixes and read
        # the words once more to allocate its first extension table.
        words = 28 * planes * n
        writer.writerow([name, t, planes, 28*planes*(n-1), 28*2*(n-1),
                         (depth+1)*words*2, 2*words*2, 16*(words >> depth),
                         16*28*2*n, 16*n, old, new, early, late, rest,
                         a["wall_s"], b["wall_s"], a["peak_B"], b["peak_B"]])

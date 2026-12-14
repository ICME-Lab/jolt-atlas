"""Compare the matched control and single signed residual storage."""
import csv
from pathlib import Path
import re
import sys

old, new, data = map(Path, sys.argv[1:4])


def bounds(file):
    log = file.read_text()
    phases = {}
    before = "start"
    high = 0
    for phase, n, live, peak in re.findall(r"^footprint,(\w+),(\d+),(\d+),(\d+)$", log, re.M):
        tag = phase + "." + n
        live, peak = int(live), int(peak)
        assert 0 < live <= peak and high <= peak
        if peak > high:
            where = (before, tag)
        high = peak
        phases[tag] = live
        before = tag
    assert before == "write.0" and high == int(re.search(r"(\d+)  peak memory footprint", log)[1])
    prep, commit = re.search(r"^state prepare (\d+) commit (\d+)", log, re.M).groups()
    opening = re.search(r"^state opening (\d+)", log, re.M)[1]
    return [*where, *[phases[k+".0"] for k in ("state_prepare", "state_inputs", "state_commit", "qa_inputs",
                                              "qa_commit", "application", "opening", "state_forms")],
            high, prep, commit, opening]


with (data / "compare.csv").open() as f:
    cases = {r["case"]: r for r in csv.DictReader(f)}
with (data / "paired.csv").open() as f:
    paired = list(csv.DictReader(f))
with (data / "storage.csv").open("x") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(("case stage height state_storage_B peak_after peak_by state_prepare_B state_inputs_B "
                "state_commit_B qa_inputs_B qa_commit_B application_B opening_B state_forms_B "
                "peak_B prepare_ns commit_ns open_ns tree_ns forms_ns wall_s").split())
    for row in paired:
        name, stage = row["case"], row["stage"]
        c = cases[name]
        t = {"54": 64, "216": 256}.get(c["panel"], 1024)
        root = old if stage == "before" else new
        state = 57 * 3 * t * 1024 * (6 if stage == "before" else 2)
        x = bounds(root / name / "infer.log")
        assert x[-4] == int(row["peak_B"]) and row["files"] == "16"
        w.writerow([name, stage, t, state, *x, row["state_tree_ns"], row["state_forms_ns"], row["wall_s"]])

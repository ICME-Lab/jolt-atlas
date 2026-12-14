"""Count the linear channel operations and locate physical high-water marks."""
import csv
from pathlib import Path
import re
import sys

work, out = map(Path, sys.argv[1:3])
with (out / "paired.csv").open() as f:
    times = {(r["case"], r["stage"]): r for r in csv.DictReader(f)}
with (out / "compare.csv").open() as f:
    cases = {r["case"]: r for r in csv.DictReader(f)}


def footprint(log, case, peak, series):
    points = re.findall(r"^footprint,(\w+),(\d+),(\d+),(\d+)$", log, re.M)
    assert points and points[-1][:2] == ("write", "0")
    before, label, high = "start", "start", 0
    for phase, j, now, lifetime in points:
        now, lifetime = int(now), int(lifetime)
        tag = phase + "." + j
        assert 0 < now <= lifetime and high <= lifetime, (case, tag, now, high, lifetime)
        # Retain all new peaks, the main boundaries and a few repeated substeps.
        if lifetime > high:
            where, label = before, tag
        if lifetime > high or int(j) == 0 or phase.startswith("qa_") or tag in (
                "trace_pack.27", "advance.23", "attention_projection.27"):
            series.writerow([case, before, tag, now, lifetime, lifetime - high])
        before, high = tag, lifetime
    return [where, label, high, peak - high]


with (out / "reads.csv").open("x") as f, (out / "footprint.csv").open("x") as g:
    table, series = (csv.writer(a, lineterminator="\n") for a in (f, g))
    table.writerow(("case height terms old_pairs new_pairs signed_products old_folded_B new_projected_B "
                    "time_rows_B old_reads_ns new_reads_ns channel_ns reload_ns other_ns "
                    "old_wall_s new_wall_s old_peak_B new_peak_B last_growth_after last_growth_by "
                    "profile_peak_B exit_minus_profile_B").split())
    series.writerow("case previous boundary live_B peak_B growth_B".split())
    for name, row in cases.items():
        log = (work / name / "infer.log").read_text()
        t = {"54": 64, "216": 256}.get(row["panel"], 1024)
        a, b = (times[name, v] for v in ("before", "after"))
        for p in a, b:
            assert p["files"] == "16" and p["bytes"] == row["packet_B"]
        old, new = (int(p["qa_reads_ns"]) for p in (a, b))
        assert new == int(row["qa_reads_ns"])
        [n] = re.findall(r"^qa terms (\d+)$", log, re.M)
        terms = int(n)
        assert terms == 28 * (48 + 48 + 80 + 48 + 64)
        [(early, late)] = re.findall(r"^qa channels (\d+) reload (\d+)$", log, re.M)
        rest = new - int(early) - int(late)
        assert 0 < rest < new
        depth = 3 if t == 1024 else 1
        mark = footprint(log, name, int(b["peak_B"]), series)
        table.writerow([name, t, terms, 28*96*t*127, (terms + 28*t)*127,
                        2*(terms + 28*(24+96))*t*128, (28*96*t*128 >> depth)*16,
                        (terms + 28*t)*128*16, 28*96*t*16, old, new, early, late, rest,
                        a["wall_s"], b["wall_s"], a["peak_B"], b["peak_B"], *mark])

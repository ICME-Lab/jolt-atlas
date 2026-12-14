"""Charge capture to the trace and locate the final increase of the process peak."""
import csv
from pathlib import Path
import re
import sys

old, new, data = map(Path, sys.argv[1:4])


def read(folder, after, rows, t, peak):
    log = (folder / "infer.log").read_text()

    def one(rx):
        matches = re.findall("^" + rx + "$", log, re.M)
        assert len(matches) == 1, (folder, rx, matches)
        return list(map(int, matches[0]))

    _, _, _, keep = one(r"state prepare (\d+) commit (\d+) side (\d+) reduced (\d+)")
    prep, commit, _, tail = one(r"qa prepare (\d+) commit (\d+) side (\d+) reduced (\d+)")
    extra = keep - tail
    phases = {key: int(ns) for key, ns in re.findall(r"^phase,(\w+),0,(\d+)$", log, re.M)}
    trace, bind = phases["trace"], phases["bind"]
    if after:
        layers, n, captured, bridge = one(r"qa forward (\d+) rows (\d+) recorded (\d+) bridge (\d+)")
        assert extra == 0 and n == rows and layers == 28 and 0 < captured < trace
        assert bridge >= tail + 28*2*1024*rows*2
    else:
        assert "qa forward" not in log
        assert extra >= 28*4*1024*rows*2
        captured, bridge = "", ""
    assert 0 < prep + commit <= bind
    high = 0
    boundary = "start"
    live = {}
    for key, i, b, p in re.findall(r"^footprint,(\w+),(\d+),(\d+),(\d+)$", log, re.M):
        tag = key + "." + i
        assert 0 < int(b) <= int(p) and high <= int(p)
        if high < int(p):
            where = (boundary, tag)
        high, boundary = int(p), tag
        live[tag] = int(b)
    assert high <= peak and boundary == "write.0"
    if high < peak:
        where = (boundary, "exit")
    positions = 28*16*rows*(rows+1)//2
    per_layer = 4*(8*t*t+rows*(2048+16)) if after else 0
    return [positions, positions * 128, extra, bridge, per_layer, trace, captured, prep, commit,
            bind, trace+bind, *where, *[live[x+".0"] for x in
            ("trace", "commit_digits", "state_prepare", "qa_inputs", "qa_commit", "opening")]]


with (data / "compare.csv").open() as f:
    cases = {r["case"]: r for r in csv.DictReader(f)}
with (data / "paired.csv").open() as f:
    records = list(csv.DictReader(f))
with (data / "forward.csv").open("x") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(("case stage rows height score_cells score_products qkv_bridge_B captured_hint_B "
                "return_per_layer_B trace_ns recorded_ns prepare_ns commit_ns bind_ns trace_bind_ns "
                "peak_after peak_by trace_B digit_B state_prepare_B qa_inputs_B qa_commit_B "
                "opening_B peak_B wall_s").split())
    for p in records:
        case, stage = p["case"], p["stage"]
        r = cases[case]
        t = {"54": 64, "216": 256}.get(r["panel"], 1024)
        n = int(r["T"])
        assert p["files"] == "16" and p["bytes"] == r["packet_B"] and n <= t
        after = stage == "after"
        d = (new if after else old) / case
        value = read(d, after, n, t, int(p["peak_B"]))
        w.writerow([case, stage, n, t, *value, p["peak_B"], p["wall_s"]])

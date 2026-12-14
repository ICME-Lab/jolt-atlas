"""Counterbalanced public-verifier measurements. Exclude all audit processes."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys


def summarize(source, output, names, fields):
    groups = defaultdict(list)
    with source.open() as f:
        for r in csv.DictReader(f):
            if int(r["block"]) > 0:
                groups[tuple(r[x] for x in names)].append(r)
    with output.open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow([*names,"processes",*fields,"min_s","max_s","min_peak_B","max_peak_B"])
        for key, rows in groups.items():
            if len(rows)>1:
                assert sorted(int(r["order"]) for r in rows) == list(range(1,len(rows)+1))
            values = []
            for name in fields:
                a = [r[name] for r in rows if r[name]]
                assert not a or len(a)==len(rows)
                values.append(median(map(float if name.endswith("_s") else int,a)) if a else "")
            clock = [float(r["verifier_s"]) for r in rows]
            peak = [int(r["peak_B"]) for r in rows]
            writer.writerow([*key,len(rows),*values,min(clock),max(clock),min(peak),max(peak)])


for entry in sys.argv[1:]:
    d = Path(entry)
    if (d / "reader.csv").is_file():
        summarize(d/"reader.csv",d/"medians.csv",["case","scheme","setup","digits"],
                  "verifier_s peak_B digit_ns claims_ns sampled_fields cache_B max_compiler_B".split())
    else:
        summarize(d/"verification.csv",d/"medians.csv",["case","scheme","setup","reader"],
                  "verifier_s peak_B first_B forms_B state_B setup_ns terminal_ns range_ns read_ns".split())

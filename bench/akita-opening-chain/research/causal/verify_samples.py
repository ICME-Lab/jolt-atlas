"""Record the first sample of each relevant verifier stage (physical bytes on Mac)."""
import csv
from pathlib import Path
import re
import sys

before, data, out = map(Path, sys.argv[1:4])
phases = "attention_projection terminal qa_ranges qa_fractions qa_forms state_tree".split()
with (data/"compare.csv").open() as src, (out/"baseline.csv").open("x") as dst:
    w=csv.writer(dst,lineterminator="\n")
    w.writerow(["case","T","R",*phases,"process_peak_B"])
    for row in csv.DictReader(src):
        text=(before/row["case"]/"verify.log").read_text()
        values=[int(re.search(r"^footprint,"+name+r",0,(\d+),",text,re.M)[1]) for name in phases]
        peak=int(row["verifier_peak_B"])
        assert max(values)<=peak and int(re.search(r"(\d+)  peak memory footprint",text)[1])==peak
        w.writerow([row["case"],row["T"],row["R"],*values,peak])

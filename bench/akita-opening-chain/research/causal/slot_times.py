"""Separate high table work from the common state opening."""
import csv
import re
import sys
from pathlib import Path

work, out = map(Path, sys.argv[1:3])
with (out/"sizes.csv").open() as a, (out/"times.csv").open("x") as b:
    w = csv.writer(b,lineterminator="\n")
    w.writerow(("case commit_ns range_ns sumcheck_ns projections projected_pairs projected_B "
                "verify_range_ns verify_sumcheck_ns verify_pairs state_trees_ns state_reduce_ns "
                "state_open_ns verify_trees_ns verify_reduce_ns").split())
    for line in csv.DictReader(a):
        case = line["case"]
        def numbers(filename, pattern):
            s = (work/case/(filename+".log")).read_text()
            return list(map(int,re.search("^"+pattern,s,re.M).groups()))
        high = r"high range (\d+) sumcheck (\d+) claims (\d+) slots (\d+) links (\d+) projected (\d+)"
        trees = r"state trees (\d+) sumcheck (\d+)"
        p, v = (numbers(k,high) for k in ("infer","verify"))
        assert p[2:5] == v[2:5] == [int(line["claims_B"])//16,int(line["slots"]),int(line["overlap"])]
        assert v[-1]==0 and p[-1] % int(line["height"]) == 0
        w.writerow([case, *numbers("infer",r"high prepare_commit (\d+) bytes 256"), *p[:3], p[-1], 32*p[-1],
                    *v[:2], v[-1], *numbers("infer",trees), *numbers("infer",r"state opening (\d+)"),
                    *numbers("verify",trees)])

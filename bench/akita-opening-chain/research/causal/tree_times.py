"""Separate tree, projection and opening work on two fully recorded proof runs."""
import csv
from pathlib import Path
import re
import sys

before, after, out = map(Path,sys.argv[1:4])
with (out/"sizes.csv").open() as src, (out/"phases.csv").open("x") as dst:
    w=csv.writer(dst,lineterminator="\n")
    w.writerow(("case variant range_ns gap_ns fractions_ns reads_ns state_trees_ns state_reduce_ns "
                "qa_open_ns state_open_ns high_claims high_slots overlap projected_pairs "
                "check_range_ns check_gap_ns check_fractions_ns check_reads_ns check_trees_ns "
                "check_reduce_ns peak_stage process_peak_B before_range_peak_B range_max_live_B "
                "through_qa_peak_B").split())
    for row in csv.DictReader(src):
        previous = None
        case = row["case"]
        for data in (before, after):
            s,v = ((data/case/(name+".log")).read_text() for name in ("infer","verify"))
            def numbers(log, pattern):
                return list(map(int,re.search("^"+pattern,log,re.M).groups()))
            qa = r"qa ranges (\d+) gap (\d+) fractions (\d+) reads (\d+)"
            state = r"state trees (\d+) sumcheck (\d+)"
            high = r"high range \d+ sumcheck \d+ claims (\d+) slots (\d+) links (\d+) projected (\d+)"
            phases = [(a,int(b),int(c)) for a,b,c in re.findall(r"^footprint,([^,]+),\d+,(\d+),(\d+)",s,re.M)]
            peak = max(c for _,_,c in phases)
            stage = next(a for a,_,c in phases if c==peak)
            live = max((b for a,b,_ in phases if a=="range_levels"),default="")
            prior = next(c for a,_,c in phases if a=="opening")
            qa_peak = next(c for a,_,c in phases if a=="qa_open")
            h = numbers(s,high)
            assert h[:-1]+[0]==numbers(v,high)
            if previous:
                if data.name not in ("window","windowall","compact","compactall","stage","stageall","scores","scoresall"):
                    assert previous[1:3]==h[1:3]
                if data.name=="reciprocals":
                    assert previous[0]+1==h[0] and previous[3]+6*int(row["height"])==h[3]
                else:
                    assert h[0]==previous[0]
            previous=h
            w.writerow([case,data.name,*numbers(s,qa),*numbers(s,state),*numbers(s,r"qa opening (\d+)"),
                        *numbers(s,r"state opening (\d+)"),*h,*numbers(v,qa),*numbers(v,state),
                        stage,peak,prior,live,qa_peak])

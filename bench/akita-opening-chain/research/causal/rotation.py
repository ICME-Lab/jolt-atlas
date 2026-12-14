"""Aggregate the complete cyclic comparisons in matched.csv."""
import csv
import statistics
import sys
from pathlib import Path


def summarize(base):
    with (base/"matched.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 18
    formats = [x["variant"] for x in rows[:6:2]]
    assert len(set(formats)) == 3
    for i, r in enumerate(rows):
        block, pos = divmod(i, 6)
        assert (int(r["block"]), int(r["order"])) == (block+1, pos//2+1)
        assert r["variant"] == formats[(block+pos//2) % 3]
        assert (r["case"], int(r["T"]), int(r["R"])) == [("wiki00",1024,1),("p1001",1024,1001)][pos%2]
        assert int(r["identical_files"]) > 0
    fields = [k for k in rows[0] if k.endswith(("_s", "_B", "_ns"))]
    with (base/"medians.csv").open("x") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["case","variant","runs","identical_files",*fields,"min_s","max_s"])
        for case in ("wiki00","p1001"):
            for v in formats:
                group = [x for x in rows if x["case"]==case and x["variant"]==v]
                assert len(group)==3 and {r["order"] for r in group}=={"1","2","3"}
                assert all(len({x[k] for x in group})==1 for k in ("packet_B","identical_files"))
                medians = [statistics.median((float if k.endswith("_s") else int)(x[k]) for x in group)
                           for k in fields]
                times = [float(x["prover_s"]) for x in group]
                line = [case,v,3,group[0]["identical_files"],*medians,min(times),max(times)]
                out.writerow(line)
                print(base.name,*line[:9],*line[-2:])


for arg in sys.argv[1:]:
    summarize(Path(arg))

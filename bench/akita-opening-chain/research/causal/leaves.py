"""Cost of delaying the common shift on every weighted range proof."""
from pathlib import Path
import csv
import re
import sys

work, out = map(Path, sys.argv[1:3])
with (out / "paired.csv").open() as f:
    times = {(r["case"],r["stage"]):r for r in csv.DictReader(f)}
with (out / "compare.csv").open() as f, (out / "leaves.csv").open("x") as target:
    w = csv.writer(target, lineterminator="\n")
    w.writerow(("case height trees leaves signed_moments avoided_writes_B restored_B grid_ns restore_ns "
                "old_trees_ns new_trees_ns old_ranges_ns new_ranges_ns old_s new_s old_peak_B new_peak_B").split())
    for r in csv.DictReader(f):
        c=r["case"]
        a,b=[times[c,k] for k in ("before","after")]
        assert all(p["files"]=="16" and p["bytes"]==r["packet_B"] for p in (a,b))
        t={"54":64,"216":256}.get(r["panel"],1024)
        leaves=57*4*1024*t+28*(200*128*t+8*t*t)+2048*t
        log=(work/c/"infer.log").read_text()
        terms=re.findall(r"^range leaves (\d+) grid (\d+) restore (\d+)$",log,re.M)
        n, grid, restore=[sum(map(int,col)) for col in zip(*terms)]
        assert n==leaves and 0<grid+restore<int(b["state_tree_ns"])+int(b["qa_ranges_ns"])
        w.writerow([c,t,len(terms),n,n//8*9,n//2*16,n//4*16,grid,restore,
                    a["state_tree_ns"],b["state_tree_ns"],a["qa_ranges_ns"],b["qa_ranges_ns"],
                    a["wall_s"],b["wall_s"],a["peak_B"],b["peak_B"]])

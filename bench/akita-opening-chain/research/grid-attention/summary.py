"""Window bootstrap for paired held prefixes, plus local integer counts."""
import csv
from pathlib import Path
import sys
import numpy as np

out = Path(sys.argv[1])
rows = list(csv.DictReader((out/"validation.csv").open()))
trace = list(csv.DictReader((out/"trace.csv").open()))
modes = list(dict.fromkeys(r["mode"] for r in rows))
groups = {m:[r for r in rows if r["mode"]==m] for m in modes}
counts = {m:[r for r in trace if r["mode"]==m] for m in modes}
for group in groups.values():
    assert [(int(r["offset"]),int(r["length"]),int(r["n"])) for r in group] == [
        (16000+20000*i,512<<(i%3),128) for i in range(12)]
rng = np.random.default_rng(28047)
sample = np.hstack([3*rng.integers(0,4,(20000,4))+i for i in range(3)])


def vec(mode,k):
    return np.array([float(r[k]) for r in groups[mode]])


stats = []
for m in modes:
    j = modes.index(m)
    if "grid" in modes:
        ref = ("q10q4" if j<7 else "joint10" if j<11 else "raw" if m=="grid" else "grid")
    else:
        ref = "direct" if m=="shaped" else "direct10" if m=="shaped10" else "r16"
    kl = vec(m,"kl")
    delta = kl-vec(ref,"kl")
    lo,hi = np.percentile(delta[sample].mean(1),[2.5,97.5])
    rec = dict(mode=m,kl=kl.mean(),ref=ref,delta=delta.mean(),lo=lo,hi=hi,
               wins=int((delta<0).sum()),max_kl=vec(m,"max_kl").max(),nll=vec(m,"nll").mean())
    rec.update({k:int(vec(m,k).sum()) for k in ("changed","strong_changed","strong","correct")})
    for k in list(counts[m][0])[3:]:
        fn = min if k.endswith("_min") else max if k.endswith(("_peak","_max","_input")) or k in (
            "excess","entries","excess_den") else sum
        rec[k] = fn(int(r[k]) for r in counts[m])
    stats.append(rec)
with (out/"summary.csv").open("w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=list(stats[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(stats)
for r in stats:
    print(r["mode"],*(round(r[k]*1e6,1) for k in ("kl","delta","lo","hi")),
          *(r[k] for k in ("changed","strong_changed","correct","gap_peak","over16","over20")))

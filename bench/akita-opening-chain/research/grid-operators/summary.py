"""Validation changes relative to the compact arithmetic on mixed projections."""
import csv
from pathlib import Path
import sys
import numpy as np

out = Path(sys.argv[1])
rows = list(csv.DictReader((out/"validation.csv").open()))
modes = list(dict.fromkeys(r["mode"] for r in rows))
groups = {m:[r for r in rows if r["mode"]==m] for m in modes}
for group in groups.values():
    assert [(int(r["offset"]),int(r["length"]),int(r["n"])) for r in group] == [
        (16000+20000*i,512<<(i%3),128) for i in range(12)]
rng = np.random.default_rng(28047)
sample = np.hstack([3*rng.integers(0,4,(20000,4))+i for i in range(3)])


def values(mode,k):
    return np.array([float(r[k]) for r in groups[mode]])


stats = []
for mode in modes:
    kl = values(mode,"kl")
    delta = kl-values("mixed","kl")
    lo,hi = np.percentile(delta[sample].mean(1),[2.5,97.5])
    rec = dict(mode=mode,kl=kl.mean(),delta=delta.mean(),lo=lo,hi=hi,
               wins=int((delta<0).sum()),max_kl=values(mode,"max_kl").max(),
               nll=values(mode,"nll").mean())
    rec.update({k:int(values(mode,k).sum()) for k in ("changed","strong_changed","strong","correct")})
    stats.append(rec)
with (out/"summary.csv").open("w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=list(stats[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(stats)

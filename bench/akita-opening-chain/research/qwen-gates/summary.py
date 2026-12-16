"""Pool the pinned rows by actual role and model."""
import csv
from pathlib import Path
import sys
import numpy as np

out = Path(sys.argv[1])
src = {n:list(csv.DictReader((out/(n+".csv")).open())) for n in ("heads","norms","projections","slices","reset")}
stats,grids = [],[]
for model in sorted({r["model"] for r in src["heads"]}):
    def get(name):
        return [r for r in src[name] if r["model"]==model]
    def col(name):
        return np.array([float(r[name]) for r in get("heads")])
    data = get("slices")
    v = dict(model=model,tensors=len(data),nbytes=sum(int(r["end"])-int(r["start"]) for r in data),
             heads=len(get("heads")),reset=int(np.sum(col("lower")>=13)))
    for key in ("bits_zero","cosine","a_norm","b_norm","a_bound"):
        for p in (0,10,50,90,100):
            v[f"{key}_{p}"] = np.percentile(col(key),p)
    for k in (8,12,16,20):
        v[f"zero_tick_{k}"] = int(np.sum(col(f"ticks{k}")==0))
    for side in "qk":
        for part in ("rotary","other"):
            ns = [r for r in get("norms") if f".{side}_" in r["projection"] and r["part"]==part]
            v[f"{side}_{part}"] = max(float(r["peak"]) for r in ns)
    for side in "ab":
        for k in (8,10,12,14,16):
            p = [r for r in get("projections") if r["projection"]==side and int(r["bits"])==k]
            rel = np.sqrt(sum(float(r["energy"])*float(r["relative"])**2 for r in p)/
                          sum(float(r["energy"]) for r in p))
            grids.append(dict(model=model,projection=side,bits=k,relative=rel,
                zero=sum(int(r["zero"]) for r in p),n=sum(int(r["n"]) for r in p),
                peak=int(max(float(r["peak"]) for r in p)),empty=int(np.sum(col(f"nonzero{k}")==0)) if side=="a" else ""))
    empty = {(r["layer"],r["head"]) for r in get("heads") if r["nonzero10"]=="0"}
    candidates = {(r["layer"],r["head"]) for r in get("heads") if float(r["lower"])>=13}
    assert empty==candidates
    if model.startswith("Qwen4"):
        assert {(i,j,k) for i,j in empty for k in "0123"}=={
              (r["layer"],r["head"],r["stream"]) for r in src["reset"]}
        assert all(144*2048*int(r["sum_q596"])<=2**596 for r in src["reset"])
    else:
        assert not empty
    stats.append(v)
for p,g in (("summary",stats),("grids",grids)):
    with (out/(p+".csv")).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(g[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(g)

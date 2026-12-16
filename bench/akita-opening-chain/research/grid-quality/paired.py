"""Paired resampling of complete windows within each length stratum."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"digit-budget"))
from screen import write

out = Path(sys.argv[1])
with (out/"windows.csv").open() as f:
    rows = list(csv.DictReader(f))
answers = json.loads((out/"generation.json").read_text())
names = list(dict.fromkeys(r["mode"] for r in rows))
preds,summary,compare = {},[],[]
for name in names:
    rs = [r for r in rows if r["mode"]==name]
    assert [(int(r["offset"]),int(r["length"])) for r in rs]==[(88000+8000*i,512<<(i%3)) for i in range(24)]
    pred = {k:np.array([float(r[k]) for r in rs]) for k in ("nll","kl","changed","correct","strong","strong_changed","max_kl")}
    preds[name]=pred
    cases = [r for r in answers if r["mode"]==name]
    assert len(cases)==10 and pred["strong"].sum()==preds["base"]["strong"].sum()
    summary.append(dict(mode=name,nll=pred["nll"].mean(),ppl=np.exp(pred["nll"].mean()),
        kl=pred["kl"].mean(),max_kl=pred["max_kl"].max(),correct=int(pred["correct"].sum()),
        changed=int(pred["changed"].sum()),strong=int(pred["strong"].sum()),
        strong_changed=int(pred["strong_changed"].sum()),
        **{k:sum(r[k] for r in cases) for k in ("exact","truncated","repeated8","generated")}))
rng = np.random.default_rng(98652)
ix = (rng.integers(0,8,(20000,8,3))*3+np.arange(3)).reshape(-1,24)
for a in names:
    for b in names:
        if a==b:
            continue
        for k in ("nll","kl","changed","correct"):
            d = preds[a][k]-preds[b][k]
            if k in ("changed","correct"):
                d*=100/128
            lo,hi = np.percentile(d[ix].mean(1),[2.5,97.5])
            compare.append(dict(a=a,b=b,metric=k,mean=d.mean(),lo=lo,hi=hi,windows_less=int((d<0).sum())))
write(out/"summary.csv",summary)
write(out/"paired.csv",compare)

"""Paired tests at fixed offsets selected before the held-out run."""
from pathlib import Path
import sys
import gc
import json
import mlx.core as mx
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"grid-aligned"))
import aligned as z
from aligned import att,run,work,out,write

windows = [(92000+8000*i,512<<(i%3)) for i in range(24)]
modes = "base q10 mixed fine_mixed raw grid r14p10 direct10 shaped10 s44 s55 s57 s77".split()
assert all(x+y<len(run.tokens) and not any(a<=x+y and x<=a+b for a,b in run.windows)
           for x,y in windows)
latest = {}


def arm(name):
    if name in run.modes:
        m,fresh,_ = run.build(name)
    elif name in ("grid","raw"):
        m,fresh = att.profile(att.arms[name])
    else:
        m,fresh = z.make(z.arms[name])
    result,stats = [],[]
    for off,n in windows:
        r = run.score(m,fresh,name,off,n)
        result.append(r)
        if name in ("raw","grid"):
            stats.append(att.observe(m,name,off,n))
        if name in z.arms:
            stats.append(z.measure(m,name,off,n))
    print(name,round(np.mean([s["kl"] for s in result]),8),sum(s["changed"] for s in result),
          sum(s["strong_changed"] for s in result),sum(s["correct"] for s in result),
          max((s["gap_peak"] for s in stats),default=0),flush=True)
    return result,stats


def summary():
    rng = np.random.default_rng(2908)
    sample = np.hstack([3*rng.integers(0,8,(30000,8))+i for i in range(3)])
    def get(name,var):
        return np.array([r[var] for r in latest[name][0]])
    rows,comparisons,stats = [],[],[]
    for m in latest:
        kl = get(m,"kl")
        loss = get(m,"nll")
        g = latest[m][1]
        info = dict(mode=m,n=int(get(m,"n").sum()),kl=kl.mean(),max_kl=get(m,"max_kl").max(),
                    nll=loss.mean(),perplexity=np.exp(loss.mean()))
        for k in ("changed","strong_changed","strong","correct"):
            info[k] = int(get(m,k).sum())
        rows.append(info)
        refs = ["base","grid","fine_mixed","shaped10"]
        if m=="grid":
            refs.append("raw")
        if m=="shaped10":
            refs.extend(["direct10","r14p10"])
        for ref in refs:
            if ref not in latest or ref==m:
                continue
            for var in ("kl","nll","changed","correct"):
                d = (get(m,var)-get(ref,var))/(128 if var in ("correct","changed") else 1)
                lo,hi = np.percentile(d[sample].mean(1),[2.5,97.5])
                comparisons.append(dict(mode=m,ref=ref,metric=var,delta=d.mean(),lo=lo,hi=hi,
                              negative=int((d<0).sum()),positive=int((d>0).sum())))
        if g:
            v = dict(mode=m)
            for key in ("rows","pairs","outputs","positive","over16","over20","over24","over32",
                        "local_changes","norm_rows","small","shaped"):
                v[key] = sum(s[key] for s in g) if key in g[0] else ""
            for key in ("q_input","k_input","v_peak","gap_peak","z_peak","d_peak","change_peak",
                        "h_max","divisor_max","add_max"):
                v[key] = max(s[key] for s in g) if key in g[0] else ""
            stats.append(v)
    write(out/"summary.csv",rows)
    if comparisons:
        write(out/"paired.csv",comparisons)
    if stats:
        write(out/"counts.csv",stats)


for name in modes:
    cache = work/(name+".json")
    if not cache.exists():
        cache.write_text(json.dumps(arm(name)))
    latest[name] = json.loads(cache.read_text())
    write(out/"test.csv",[r for a,b in latest.values() for r in a])
    for tag,group in (("mass",("grid","raw")),("roots",z.arms)):
        s = [r for m,(a,b) in latest.items() if m in group for r in b]
        if s:
            write(out/(tag+".csv"),s)
    summary()
    gc.collect()
    mx.clear_cache()

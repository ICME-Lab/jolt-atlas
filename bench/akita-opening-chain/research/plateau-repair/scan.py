"""I0498. Exhaustive displacement maps on the observed gap envelope."""
from pathlib import Path
import csv,hashlib,math,sys
import numpy as np
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/"research/quality-confirm"))
from compare import interval
out=base/"results/plateau-repair"
def load(f):
    with (out.parent/(f+".csv")).open() as fp:return list(csv.DictReader(fp))
def save(name,rows):
    with (out/(name+".csv")).open("w") as f:
        w=csv.DictWriter(f,rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
tag="group17p10"
rows=load("quality-confirm/items")
base0={r["item"]:r for r in rows if r["mode"]=="base"}
candidates={r["item"]:r for r in rows if r["mode"]==tag}
assert base0.keys()==candidates.keys() and len(base0)==1063
a=[candidates[k] for k in sorted(base0,key=int)]
z=[base0[k] for k in sorted(base0,key=int)]
assert all((i["question_sha256"],i["prompt"])==(j["question_sha256"],j["prompt"]) for i,j in zip(a,z))
B=1<<17
peak=max(int(r["gap"])for r in a)
labels=[r for r in load("unit-calibration/labels") if r["mode"]==tag]
plan=[r for r in load("unit-calibration/placement") if r["mode"]==tag]
assert {r["n"] for r in plan}=={r["n"]for r in labels} and len(plan)==224 and len(labels)==6
T=max(int(r["T"]) for r in labels)
P=2**64-59
assert max(int(v["pairs"]) for v in a)*65536<P
assert all(int(r["overflow"])==(int(r["gap"])>=B) for r in a)
g=np.arange(peak+1)
width=(peak+T+2)//2
assert width<=B and 2*width-T>peak>=2*(width-1)-T
maps=[]
for row in labels:
    n=int(row["n"])
    t=int(row["T"])
    f=np.floor(65536*np.exp(-g/(64*math.sqrt(128)*(n/16)**2))+.5).astype("<i4")
    assert hashlib.sha256(f[:B]).hexdigest()==row["table"]
    assert np.all(f[:t]>0) and np.all(f[t:]==0) and f[0]==65536
    for rule,cap,step in [("period",B,B-t),("common",B,B-T),("short",B,peak+1-B),("minimum",width,width-T)]:
        assert 0<step<=cap-t
        forced=g>=cap
        allowed=g>=t+step
        assert np.all(allowed|~forced)
        for mask in (forced,allowed):
            x=g-mask*step
            assert int(x.min())==0 and int(x.max())<cap
            assert np.array_equal(f[x],f) and np.array_equal(x==0,g==0) and np.all(f[x[mask]]==0)
        maps.append(dict(rule=rule,n=n,T=t,groups=sum(int(w['n'])==n for w in plan),width=cap,step=step,
            peak=peak,forced=int(forced.sum()),free=int((allowed&~forced).sum()),max_corrected=peak-step,
            coverage=cap+step-1,table=row["table"]))
save("maps",maps)
control=[]
for name,fld in [("frozen_direct","eligible"),("posthoc_displacement","correct")]:
    cmp=[int(r[fld])-int(b["correct"])for r,b in zip(a,z)]
    w,l=cmp.count(1),cmp.count(-1)
    n=len(a)
    lo,hi=interval(n,w,l)
    control.append(dict(rule=name,n=n,bf=sum(int(b["correct"]) for b in z),score=sum(int(r[fld])for r in a),
        wins=w,losses=l,pp=100*(w-l)/n,lo=lo,hi=hi,excess=sum(int(r["overflow"]) for r in a),
        recovered=sum(int(r[fld])-int(r["eligible"])for r in a),max_gap=peak))
save("scores",control)
print(width,T,len(maps)*(peak+1)*2)
print(control)

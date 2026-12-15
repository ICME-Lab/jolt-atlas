"""Aggregate I0203 after the host has checked all work receipts."""
from pathlib import Path
from collections import defaultdict
from statistics import median, mean
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys

raw,out,host=map(lambda s:Path(s).resolve(),sys.argv[1:4])
out.mkdir(exist_ok=True,parents=True)
ref=out.parent/"cuda-leaves"
if len(sys.argv)>4:
    ref=Path(sys.argv[4]).resolve()


def emit(name,data):
    with (out/(name+".csv")).open("w") as f:
        w=csv.DictWriter(f,list(data[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def med(rows,k):
    return round(median(float(r[k]) for r in rows),3)


def percentile(a,x):
    return sorted(a)[math.ceil(x*len(a))-1]


info=json.loads((raw/"device.json").read_text())
levels=info.pop("levels")
assert len(levels)==4 and [r["kernel"] for r in levels]==["cyclic","original","original","cyclic"]
expected=(ref/"checks.csv").read_bytes()
info["levels_digest"]=hashlib.sha256(expected).hexdigest()
info["prefix_digest"]=hashlib.sha256((raw.parent/"prefix.bin").read_bytes()).hexdigest()
samples=[]
for r in levels:
    assert r["checks"].encode()==expected and len(r["samples"])==384
    sha=r["device"]["sha256"]
    if r["kernel"]=="cyclic":
        assert sha==info["sha256"]
    else:
        assert sha==json.loads((ref/"device.json").read_text())["sha256"]
    samples.extend(dict(implementation=r["kernel"],run=r["repetition"],**x) for x in r["samples"])
emit("levels",samples)
out.joinpath("device.json").write_text(json.dumps(info,indent=2)+"\n")
for f in ("checks.csv","samples.csv","resources.csv"):
    shutil.copyfile(raw/f,out/f)
with (out/"verification.csv").open("wb") as f:
    subprocess.run([host,out/"checks.csv"],stdout=f,check=True)

pairs=defaultdict(list)
for x in samples:
    pairs[(x["variant"],x["implementation"],int(x["depth"]),int(x["shifts"]))].append(x)
counts={(int(v["depth"]),int(v["shifts"])):int(v["calls"])
        for v in rows(ref/"medians.csv") if v["variant"]=="two"}
mix=[]
detail=[]
for m in ("two","three","separate","eager"):
    for impl in ("original","cyclic"):
        dev=wall=0
        for (n,g),count in counts.items():
            rr=pairs[(m,impl,n,g)]
            assert len(rr)==24
            a,b=med(rr,"device_us"),med(rr,"wall_us")
            dev+=a*count
            wall+=b*count
            detail.append(dict(variant=m,implementation=impl,depth=n,shifts=g,calls=count,
                               device_us=a,wall_us=b,first_run_us=med(rr[:12],"device_us"),
                               second_run_us=med(rr[12:],"device_us")))
        mix.append(dict(variant=m,implementation=impl,device_us=round(dev,3),wall_us=round(wall,3)))
emit("level_medians",detail)
emit("mix",mix)

records=rows(out/"samples.csv")
perms=[]
for count in (1,13,28,241,512):
    for m in ("original","cyclic"):
        rr=[v for v in records if v["kind"]=="permutation" and int(v["job"])==count and v["variant"]==m]
        assert len(rr)==24
        us=med(rr,"device_us")
        perms.append(dict(count=count,variant=m,device_us=us,per_permutation_us=round(us/count,4),
                          sync_us=med(rr,"sync_us")))
emit("serial",perms)
valid=rows(out/"verification.csv")
nblocks=max(int(r["sample"]) for r in valid)
assert len(valid)==nblocks*8*6
wire={(int(r["target"]),int(r["sample"]),int(r["job"])):r for r in valid}
assert len(wire)==len(valid)
work=defaultdict(list)
speeds=defaultdict(list)
for r in records:
    if r["kind"]!="work":
        continue
    t,k,j=key=tuple(int(r[f]) for f in ("target","sample","job"))
    assert wire[key]["nonce"]==r["nonce"] and wire[key]["bits"]==r["bits"]
    if r["variant"] in ("plain","threadScan"):
        work[key].append(r)
    speeds[int(r["bits"]),r["variant"]].append(r)
assert set(work)==set(wire)
assert all(len(a)==1 for a in work.values())
modes=[]
for (w,m),rr in sorted(speeds.items()):
    useful=sum(int(r["nonce"])+1 for r in rr) if w else 0
    times=[float(r["device_us"]) for r in rr]
    modes.append(dict(bits=w,variant=m,samples=len(rr),blocks=rr[0]["blocks"],median_us=med(rr,"device_us"),
                      sync_us=med(rr,"sync_us"),mean_us=round(mean(times),3),min_us=min(times),
                      p90_us=percentile(times,.9),maximum_us=max(times),least_hit_trials=useful,
                      useful_G_trials_s=round(useful/(1000*sum(times)),5)))
emit("search",modes)
trials=[]
for t in range(100,129,4):
    for k in range(1,nblocks+1):
        for schedule,idx in [("joint",(0,1)),("split",(2,3,4,5))]:
            ks=[(t,k,j) for j in idx]
            rr=[work[key][0] for key in ks]
            actual=sum(int(r["nonce"])+1 for r in rr if int(r["bits"]))
            expected=sum(1<<int(r["bits"]) for r in rr if int(r["bits"]))
            trials.append(dict(target=t,schedule=schedule,sample=k,ideal_mean_trials=expected,least_hit_trials=actual,
                               wire_B=sum(int(wire[key]["wire_B"]) for key in ks),
                               verify_ns=sum(int(wire[key]["verify_ns"]) for key in ks),
                               **{a:round(sum(float(r[a]) for r in rr),3) for a in
                                  ("device_us","sync_us","return_us","setup_us")}))
emit("trials",trials)
cost=[]
for t in range(100,129,4):
    for m in ("joint","split"):
        rr=[x for x in trials if x["target"]==t and x["schedule"]==m]
        times=[x["device_us"] for x in rr]
        cost.append(dict(target=t,schedule=m,samples=len(rr),ideal_mean_trials=rr[0]["ideal_mean_trials"],
                         observed_mean_trials=round(mean(x["least_hit_trials"] for x in rr),2),
                         device_median_us=med(rr,"device_us"),device_mean_us=round(mean(times),3),
                         p90_us=percentile(times,.9),max_us=max(times),sync_us=med(rr,"sync_us"),
                         return_us=med(rr,"return_us"),wire_B=med(rr,"wire_B"),
                         host_verify_ns=med(rr,"verify_ns")))
emit("profiles",cost)
print(len(valid),"verified",sum(int(r["writer"]) for r in valid),"also written on host",
      sum(int(r["mutations"]) for r in valid),"negative continuations",len(samples),"level records")

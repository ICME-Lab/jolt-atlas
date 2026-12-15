"""Audit the first Omega batch's integer replay, then count all consecutive request windows."""
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np
out=Path(sys.argv[1])
base=out.parent
source=out/"h100"
r=json.loads((source/"checked.json").read_text())
a=np.load(source/"routes.npy",allow_pickle=False)
checks=dict(line.split()[::-1] for line in (out/"inputs.sha256").read_text().splitlines())
for key,name in [("inputs","requests.bin"),("policy","policy.txt"),("KL","KL.bin")]:
    assert r[key]==checks[name]
assert checks["source.json"]==hashlib.sha256((out/"source.json").read_bytes()).hexdigest()
assert checks["targets.csv"]==hashlib.sha256((base/"omega/unseen/targets.csv").read_bytes()).hexdigest()
assert len(r["shards"])==5 and hashlib.sha256("".join(
    f"{h}  Llama-4-Maverick-17B-128E-Instruct-UD-Q4_K_XL-{i:05d}-of-00005.gguf\n"
    for i,h in enumerate(r["shards"],1)).encode()).hexdigest()==checks["weights.sha256"]
assert r["routes"]==hashlib.sha256((source/"routes.npy").read_bytes()).hexdigest()
assert r["checks"]=="passed" and r["tensors"]==434
assert r["wsums"]=="689cd1d0e84e6c6059cd1c4056c8532a436d88f7fa3803d835d2964be33eb519"
assert a.shape==(24,24,1024) and a.dtype==np.uint8 and a.max()<128
for table,key in [("targets","token"),("native","y"),("akita","y")]:
    rows=list(csv.DictReader((base/"omega/unseen"/(table+".csv")).open()))
    assert r["tokens"]==[int(v[key]) for v in rows[:24]]
def save(name,cols,records):
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(cols.split())
        w.writerows(records)
def used(x):
    return np.array([np.count_nonzero(np.bincount(v.ravel(),minlength=128)) for v in x])
rows=[]
for l,layer in enumerate(a):
    histogram=np.bincount(layer.ravel(),minlength=128)
    singles=[len(np.unique(req)) for req in layer]
    rows.append([2*l+1,min(singles),sum(singles),max(singles),np.count_nonzero(histogram),
                 histogram.min(),histogram.max(),np.count_nonzero(histogram==1)])
save("layers","layer min_single sum_single max_single batch_experts min_hits max_hits singletons",rows)
unit=3*5120*8192
common=399676866560-24*128*unit
cost=np.zeros(24,dtype=np.int64)
for name,(_,_,n,_) in json.loads((out/"source.json").read_text())["ranges"].items():
    if "_exps." in name:
        assert n%128==0
        cost[int(name.split('.')[1])//2]+=n//128
assert sum(cost)*128==223472517120
records=[]
for length in [1,16,64,256,512,1024]:
    for b in [1,2,4,8,12,16,24]:
        s=np.stack([used(a[:,i:i+b,:length]) for i in range(25-b)])
        total=s.sum(axis=1)
        bytes_saved=(128-s)@cost
        records.append((length,b,len(total),total.min(),round(float(total.mean()),3),total.max(),
                        int((total==3072).sum()),int(total[0]),int(common+total[0]*unit),
                        int(bytes_saved[0]),round(float(bytes_saved.mean()),1)))
save("support","positions requests windows min_active mean_active max_active all_active first_active first_entries first_routed_saved_B mean_routed_saved_B",records)
print("full position counts",*[v for v in records if v[0]==1024],sep="\n")
times=list(csv.DictReader((source/"reads.csv").open()))
assert len(times)==96 and sum(int(x["entries"]) for x in times)==386547056640
assert {(int(x["layer"]),x["matrix"],int(x["offset"])) for x in times}=={
    (l,k,o) for l in range(1,48,2) for k,o in [("Wgr",0),("Wur",0),("Wdr",0),("Wdr",4096)]}
print("routed projection, device ms",sum(float(r["device_ms"]) for r in times))

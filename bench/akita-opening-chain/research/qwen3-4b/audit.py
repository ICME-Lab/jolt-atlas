"""Replay the GPU audit log against the integer histories. No checkpoint is needed."""
import csv
import hashlib
from pathlib import Path
import statistics
import sys

results=Path(__file__).resolve().parents[2]/"results"
folder=Path(sys.argv[1])
assert __debug__
def table(name):
    with (results/"qwen4b"/("head"+name+"4.csv")).open() as f:
        return [row for row in csv.DictReader(f) if row['arm']=='head']
layers={(r["history"],int(r["depth"])):r['state_sha256'] for r in table("layers")}
last={r["history"]:r["h_sha256"] for r in table("addresses")}
top={r["history"]:r["winner_sha256"] for r in table("quality") if r["history"] in last}
assert len(layers)==288 and len(last)==len(top)==8
rows={}
roots=[]
markers=set()
times={}
for line in (folder/"audit.log").read_text().splitlines():
    mark,name,*args=line.split()
    if mark=="root":
        roots.append(int(name))
    if mark=="batch":
        assert name not in rows and int(args[0])==0, line
        rows[name]=dict(history=name,listed=int(args[1]),layers=0,edits=0,wide=0,jumps=0,predecessors=0,
                        checked=0,digest="",forward_ms="")
    if mark=="dirs":
        for field,val in zip(("edits","wide","jumps","predecessors"),args,strict=True):
            rows[name][field]=int(val)
    if mark=="output":
        assert name not in markers and int(args[0])==0,line
        markers.add(name)
        if name in last:
            assert (last[name],top[name])==tuple(args[1:]),line
            rows[name].update(checked=1023,digest=top[name])
        else:
            ids=[int(v) for v in (folder/(name+".txt")).read_text().split()]
            n=21 if name=="sum" else 24
            assert len(ids)==(41 if name=="sum" else 1025)
            eos=next((i for i,v in enumerate(ids[n:]) if v in (151643,151645)),None)
            assert eos==(11 if name=="sum" else None)
            print(name,"first EOS",eos)
            payload=b"".join(v.to_bytes(4,"little") for v in ids[n:])
            rows[name].update(checked=len(ids)-n,digest=hashlib.sha256(payload).hexdigest())
    if mark=="state" and name in last:
        assert layers.pop((name,int(args[0])))==args[1],line
        rows[name]['layers']+=1
    if mark=="forward_ms":
        times.setdefault(name,[]).append(float(args[0]))
assert not layers and roots==list(range(4))
assert markers==set(rows)==set(last)|{"history","space","sum"}
assert times.keys()=={"history","space"}
for name,ts in times.items():
    assert len(ts)==6
    rows[name]["forward_ms"]=statistics.median(ts[1:])
    print(name,ts[1:],rows[name]["forward_ms"])
with (folder/"audit.csv").open("w") as f:
    w=csv.DictWriter(f,next(iter(rows.values())),lineterminator="\n")
    w.writeheader();w.writerows(rows.values())
print(len(last),sum(r['layers'] for r in rows.values()),sum(r['checked'] for r in rows.values()))

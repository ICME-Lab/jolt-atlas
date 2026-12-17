"""Recover the archived p1001 request and compare logical layouts."""
import csv
import hashlib
import json
from pathlib import Path
import struct
import sys
import tarfile

results=Path(__file__).resolve().parents[2]/"results"
archive=results/"direct-bins/public.tar.xz"
sha="e0b27974a2cd0409ebda9bba85f1823ebf91db032946959c59f8ce9c77fb5f03"

def request(path):
    with tarfile.open(archive) as f:
        for entry in f:
            if not entry.isfile() or entry.size!=4108:
                continue
            data=f.extractfile(entry).read()
            if hashlib.sha256(data).hexdigest()!=sha:
                continue
            p,r,*ids=struct.unpack("<1027I",data)
            assert (p,r)==(24,1001) and not set(ids[p:]) & {151643,151645}
            path.write_text(json.dumps(dict(prompt=ids[:p],response=ids[p:],policy="greedy",limit=r)))
            return
    raise ValueError("p1001 not found")

def inventory(path,out):
    data=json.loads(path.read_bytes())
    with (results/"direct-bins/groups.csv").open() as f:
        v=[r for r in csv.DictReader(f) if r["case"]=="w1g1-direct-120"]
    old=[(int(t["claims"])<<int(t["variables"]),b) for t,b in zip(v,[12,3,16,8,16,16],strict=True)]
    new=[(data[k],16) for k in ("model_cells","trace_cells","histogram_cells")]
    rows=[]
    for label,a in [("q10",old),("once24",new)]:
        for category,subset in [("model",a[:1]),("online",a[1:])]:
            rows.append(dict(case=label,category=category,groups=len(subset),
                             cells=sum(n for n,b in subset),packed_bytes=sum(n*b//8 for n,b in subset)))
    with out.open("w") as f:
        w=csv.DictWriter(f,rows[0],lineterminator="\n")
        w.writeheader();w.writerows(rows)
if len(sys.argv)==2:
    request(Path(sys.argv[1]))
else:
    inventory(*map(Path,sys.argv[1:]))

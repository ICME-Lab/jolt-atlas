"""Signed Akita envelopes for a single registered read of all recurrent gate rows."""
import csv
import hashlib
from pathlib import Path
import sys
import numpy as np

work,out = map(Path,sys.argv[1:])
receipts = list(csv.DictReader((out/"slices.csv").open()))
records = []


def tensor(r):
    start,end = int(r["start"]),int(r["end"])
    for p in (work/r["model"]).glob(r["shard"]+"-*"):
        a,b = map(int,p.name.rsplit("-",2)[-2:])
        if a<=start and b>=end:
            data = p.read_bytes()[start-a:end-a]
            assert hashlib.sha256(data).hexdigest()==r["sha256"] and r["dtype"]=="BF16"
            return ((np.frombuffer(data,"<u2").astype("<u4")<<16).view("<f4")
                    .reshape(tuple(map(int,r["shape"].split("x")))))
    raise FileNotFoundError(r["tensor"])


def lut(base,power,peak):
    z = np.arange(-peak,peak+1,dtype=np.int64)
    r = z.copy()
    p,n = np.zeros_like(r),np.zeros_like(r)
    top = 0
    for a in (base**j for j in reversed(range(power))):
        stop = (a+a//base)//2
        units = np.sign(r)*np.maximum(0,(abs(r)-stop+a-1)//a)
        p += np.maximum(units,0)
        n += np.maximum(-units,0)
        top = max(top,int(abs(units).max()))
        r -= units*a
    assert not r.any() and (p+n).max()*512<2**32
    return ((p<<32)+n).astype(np.uint64),top


for model in sorted({r["model"] for r in receipts}):
    raw = {(int(r["tensor"].split(".")[3]),r["tensor"].split(".")[-2][-1]):tensor(r)
           for r in receipts if r["model"]==model and ".in_proj_" in r["tensor"]}
    layers = sorted(set(i for i,s in raw))
    dim = raw[layers[0],"a"].shape[-1]
    w = dim.bit_length()-1
    assert (len(layers),dim) in ((24,4096),(30,2048))
    X = np.zeros((32,2,32,dim),np.float64)
    X[:len(layers)] = np.stack([[raw[i,s] for s in "ab"] for i in layers])
    high = list(range(w+10,w+5,-1))
    masks = dict(contiguous=list(range(9)),rows=list(range(w,w+9)),
                 layers=high+[w+5,w+4,w+3,w+2],
                 columns=high+[w+5,w-1,w-2,w-3],
                 mixed=high+[w+5,w-1,w+4,w-2],
                 balanced=high+[w+4,w-1,w-2,w-3],
                 spaced=[w+10,w+9,w+8,w+5,w+4,w+3,w-1,w-3,w-5])
    for q in (8,9,10,11,12,13,14):
        codes = np.floor(X*(1<<q)+.5).astype(np.int32)
        cap = int(abs(codes).max())
        for b,power in ((20,2),(24,3)):
            table,dmax = lut(b,power,cap)
            entry = table[codes+cap].reshape((2,)*(w+11))
            for policy,bits in masks.items():
                rem = sorted(set(range(w+11))-set(bits),reverse=True)
                axes = [w+10-i for i in rem+bits[::-1]]
                packed = entry.transpose(axes).reshape(-1,2,256).sum(-1,dtype=np.uint64)
                for k in (8,9):
                    a = packed if k==8 else packed.sum(-1,dtype=np.uint64)
                    p,n = (a>>32).astype(np.int64),(a&(2**32-1)).astype(np.int64)
                    mass = p+n
                    bound = (b//2-1)*mass+np.maximum(p,n)
                    assert ((2*bound)==(b-1)*mass+abs(p-n)).all()
                    records.append(dict(model=model,layers=len(layers),weight_bits=q,radix=b,
                        width=2**k,mask=policy,axes=" ".join(map(str,bits[:k])),
                        code_cap=cap,digit_cap=dmax,groups=mass.size,mass=int(mass.sum()),
                        universal_fail=int((b-1)*int(mass.sum())>65534*mass.size),
                        largest=int(mass.max()),peak=int(bound.max()),over=int((bound>32767).sum())))
                    if k==8 and policy=="contiguous" and q in (10,12):
                        print(model,b,q,int(bound.max()),int((bound>32767).sum()),flush=True)
with (out/"masks.csv").open("w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
for m in sorted({r["model"] for r in records}):
    for b in (20,24):
        for k in (256,512):
            print(m,b,k,*(min(r["peak"] for r in records if
                  (r["model"],r["radix"],r["width"],r["weight_bits"])==(m,b,k,q)) for q in range(8,15)))

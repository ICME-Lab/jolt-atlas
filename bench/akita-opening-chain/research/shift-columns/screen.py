"""I0309. Exact slot counts, lower bounds by minors, and constrained catalogs."""
import csv
import hashlib
import itertools
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

if not __debug__:
    raise RuntimeError("assertions required")
model,exe,out=map(Path,sys.argv[1:])
out.mkdir(parents=True,exist_ok=True)
prior=Path(__file__).resolve().parents[2]/"results"
F=2**64-59
radices=(3,5,7,9,11,13,15,17,21,25,33)
cap=32767
def read(name):
    with (prior/name).open() as f:
        return list(csv.DictReader(f))


def save(name,rows):
    with (out/(name+".csv")).open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def ceil(a,b):
    return (a+b-1)//b


def digits(t,b):
    n=1
    while b**n<2*t+1:
        n+=1
    return n


def expansion(z,b,k):
    c=b//2
    for _ in range(k):
        q=(z+c)//b
        v=z-q*b
        assert np.abs(v).max()<=c
        yield v
        z=q
    assert not np.any(z)


def optimum(mass,e,N):
    # Zero columns inside an interval contribute to the span, not its load.
    n,d=mass.shape
    assert d<=e
    sums=np.zeros((n,d+1),dtype="i8")
    sums[:,1:]=mass.cumsum(1)
    best=[sums[:,0]]
    for j in range(1,d+1):
        vals=[]
        for i in range(j):
            used=ceil(sums[:,j]-sums[:,i],N)
            vals.append(best[i]+e*used+(j-i-1)*(used!=0))
        best.append(np.minimum.reduce(vals))
    copies=ceil(sums[:,-1],N)
    spans=best[-1]-copies*e
    assert np.all((spans>=0)&(spans<d))
    return copies,best[-1]


def check_optimum():
    cases=0
    for d in range(1,5):
        for a in itertools.product(range(3),repeat=d):
            units=[j for j,t in enumerate(a) for _ in range(t)]
            for N in range(1,5):
                # Partition the sorted units at arbitrary unit boundaries.
                cost=[0]
                for j in range(1,len(units)+1):
                    cost.append(min(cost[i]+d+units[j-1]-units[i] for i in range(max(0,j-N),j)))
                k,best=optimum(np.array([a]),d,N)
                assert best[0]==cost[-1] and k[0]==ceil(len(units),N)
                cases+=1
    print("Ordered cost comparisons",cases)


def rank(binary):
    basis={}
    for bits in binary:
        x=int.from_bytes(bits,"little")
        while x:
            k=x.bit_length()
            if k not in basis:
                basis[k]=x
                break
            x^=basis[k]
    return len(basis)


def minors(vectors,depth,s,e):
    # Arrays have axes [row, digit, bit-packed column]. The last plane is decoded.
    a=t=full=blocks=0
    for i in range(0,len(vectors),s):
        g=vectors[i:i+s]
        left=rank(g[:,:-1,:].reshape(-1,g.shape[-1]))
        right=rank(g[:,-1,:])
        possible=int(depth[i:i+s].sum())
        assert right<=left<=possible
        assert left+(e-1)*right<=1024
        a+=left
        t+=right
        full+=int(left==possible and right==len(g))
        blocks+=1
    return dict(groups=blocks,saturated=full,encoded=a,decoded=t,
                upper_rank=int(depth.sum()),rank_slots=a+(e-1)*t)


def totals(name,l,w,bound,b,chosen,counts,e,field,signed):
    n,m=w.shape
    d=digits(bound,b)
    N=cap//(b//2)
    copies,length=optimum(counts,e,N)
    peak=int(copies.max())
    depth=((counts>0)*np.arange(1,d+1)).max(axis=1)
    assert depth.min()>0
    H=int(counts.sum())
    record=dict(name=name,layer=l,n=n,m=m,radix=b,e=e,d=d,N=N,mass=H,
                peak=int(counts.sum(1).max()),copies=int(copies.sum()),max_k=peak,
                deep=int((depth==d).sum()),split=int((copies>1).sum()),
                sum_depth=int(depth.sum()),slots=int(length.sum()),
                ideal=int((depth+e-1).sum()),uniform=n*peak*(d+e-1),mass_slots=ceil(e*H,N))
    assert record["slots"]>=record["mass_slots"]
    census.append(record)
    if b==chosen:
        R=1<<(d+e-2).bit_length()
        assert R<=1024
        r=minors(signed,depth,1024//R,e)
        assert r["rank_slots"]<=record["ideal"]
        bounds.append(dict(**record,R=R,components=1+field,**r))


def matrix(name,l,w,maximum,variants):
    n,m=w.shape
    assert np.abs(w).max()<=maximum
    c=variants[0][2]
    assert all(t[2]==c for t in variants)
    d=digits(maximum,c)
    # Exact, small integer dot products via a histogram per row.
    tables={b:np.stack(list(expansion(np.arange(maximum+1),b,digits(maximum,b))),axis=1) for b in radices}
    L=np.abs(np.hstack(list(tables.values()))).astype("f8")
    assert m*L.max()<2**53
    freq=[]
    for j in range(0,n,512):
        v=np.abs(w[j:j+512].astype("i8"))
        ids=v+(maximum+1)*np.arange(len(v))[:,None]
        count=np.bincount(ids.ravel(),minlength=len(v)*(maximum+1)).reshape(len(v),-1)
        freq.append((count.astype("f8")@L).astype("i8"))
    # Exact rank lower bounds over Q from parity minors. Use actual signs for replay.
    all_masses=np.vstack(freq)
    pieces=list(expansion(w,c,d))
    vectors=np.stack([np.packbits(x&1,axis=1) for x in pieces+[w]],axis=1)
    offset=0
    for b,lut in tables.items():
        end=offset+lut.shape[1]
        z=all_masses[:,offset:end]
        if b==c:
            for j,t in enumerate(pieces):
                assert np.array_equal(z[:,j],np.abs(t).sum(1))
        for postfix,upper,chosen in variants:
            totals(name+postfix,l,w,maximum,b,chosen,z,digits(upper,b),int(upper==(F-1)//2),vectors)
        offset=end


def replay(w):
    saved=prior/"head-images"
    x=list(map(int,(saved/"residual.txt").read_text().split()))
    h=math.isqrt(4295+4*sum(v*v for v in x))
    g=np.fromfile(model/"model",dtype="<i4",count=1024,offset=28*9216)
    y=np.array([(v*((2**31+h)//(2*h))*int(t)+2**23)//2**24 for v,t in zip(x,g)],dtype="i8")
    u=np.stack(list(expansion(y,11,6)),axis=1)
    assert int(np.abs(y).max())<=505680
    z=np.zeros((len(w),8),dtype="i8")
    for start in range(0,len(w),1024):
        for a,piece in enumerate(expansion(w[start:start+1024],11,3)):
            z[start:start+len(piece),a:a+6]+=piece.astype("i8")@u
    assert np.abs(z).max()<=cap
    scores=z@(11**np.arange(8,dtype="i8"))
    digest=hashlib.sha256(scores.astype("<i8").tobytes()).hexdigest()
    assert digest==read("head-images/witness.csv")[0]["score_sha256"]
    save("replay",[dict(rows=len(w),input_digits=6,weight_digits=3,radix=11,
                         minimum=z.min(),maximum=z.max(),nonzero=np.count_nonzero(z),digest=digest)])


def catalog(log,count):
    if (log,count) not in cache:
        proc=subprocess.run([exe,"16",str(log),str(count)],capture_output=True,text=True,timeout=900)
        if proc.returncode:
            cache[log,count]=None
            declines.append(dict(log=log,count=count,reason=proc.stderr.splitlines()[-1][:220]))
            return None
        row,=csv.reader(proc.stdout.splitlines())
        assert row[:4]==["trace","1",str(log),str(count)]
        fields="digits partials packed images responses first recursive setup commitment_B payload_B catalog_B".split()
        v=dict(zip(fields,map(int,row[4:-1]),strict=True))
        w,D,_,P,b,h,B,rho,_,_=map(int,row[-1].split("/"))
        assert w==count and D*P*b==1<<log and h==1 and B==16
        assert v["digits"]==count<<log and v["images"]==w*D*b*rho
        cache[log,count]=dict(log=log,count=count,D=D,P=P,rho=rho,**v,geometry=row[-1])
    return cache[log,count]


def price(name,n,m,layers,R,k,components,slots):
    group=(n*R-1).bit_length()
    for bits in sorted(set((0,(layers-1).bit_length()))):
        count=ceil(layers,1<<bits)*components*k*slots
        p=catalog(group+bits,count)
        if not p:
            continue
        D,P,rho=(p[k] for k in ("D","P","rho"))
        assert D%R==0
        # One base per input column per real-layer segment per copy per block.
        basis=8*D*rho*m*layers*k*ceil(n*R,D*P)
        costs.append(dict(name=name,layers=layers,n=n,m=m,R=R,k=k,components=components,
                        slots=slots,joined=1<<bits,source_B=2*p["digits"],W_B=2*n*m*layers,
                        image_B=basis,disclose_B=8*p["images"],**p))


def routed():
    rows=read("low-bit-operators/widths.csv")
    for src,n,m,layers in [("Wh",202048,5120,1),("Wgr",8192,5120,128*24),
                           ("Wur",8192,5120,128*24),("Wdr",5120,8192,128*24)]:
        row=next(r for r in rows if r["source"]==src)
        assert int(row["count"])==n*m*layers and int(row["max_width"])<=13
        for b in radices:
            x=np.arange(4097,dtype="i8")
            vals=np.abs(np.stack(list(expansion(x,b,digits(4096,b))))).sum(0)
            nz=int(row["nonzero"])
            # All inequalities hold pointwise for every admitted positive magnitude.
            opts=[(nz*int(vals.max()),0,0,1,int(vals.max()))]
            for k in (1,2):
                moment=int(row["abs_sum" if k==1 else "square_sum"])
                for shift in range(23):
                    scale=1<<shift
                    bias=int((scale*vals[1:]-x[1:]**k).max())
                    opts.append(((bias*nz+moment)//scale,k,1,scale,bias))
            top,power,num,den,off=min(opts)
            assert np.all(vals[1:]*den<=off+num*x[1:]**power)
            N=cap//(b//2)
            d=digits(4096,b)
            public=src=="Wh"
            e=digits(2047 if public else (F-1)//2,b)
            if d>e:
                continue
            limit=ceil(m*int(vals.max()),N)
            upper=min(limit*layers*n,(top+(N-1)*layers*n)//N)
            assert nz<=top and upper*N>=nz
            summary.append(dict(name=src,n=n,m=m,layers=layers,b=b,d=d,e=e,capacity=N,
                                max_mass=int(vals.max()),mass_upper=top,power=power,num=num,den=den,bias=off,
                                copies_limit=limit,copies_upper=upper,slots_upper=upper*e+n*layers*(d-1),
                                mass_slots_lower=ceil(nz*e,N)))
            if b==(5 if public else 7) and src!="Wur":
                # One head, or one expert. Count gate and up together for one expert.
                R=1<<(e+d-2).bit_length()
                for slots in ([1,24] if public else [1]):
                    price(src if public else src+"-one",n if src!="Wgr" else 2*n,
                          m,1,R,limit,1 if public else 2,slots)


check_optimum()
census,bounds,costs,summary,declines,cache=[],[],[],[],[],{}
archive=read("qwen3-q10-fold.csv")
U=(F-1)//2
sha=hashlib.sha256()
head=np.vstack([np.memmap(model/f"w{i:02}.i16",mode="r",dtype="<i2",shape=(16384,1024))
                for i in range(28,38)])[:151936]
assert hashlib.sha256(memoryview(head)).hexdigest()==read("head-images/qwen.csv")[0]["digest"]
replay(head)
matrix("head",0,head,326,[("-known",505680,11),("-field",U,11)])
del head
print("Head rank and reconstruction checked",flush=True)
for l in range(28):
    a=np.memmap(model/f"w{l:02}.i16",mode="r",dtype="<i2",shape=(16,1024,1024))
    for i,w in enumerate([a[:2].reshape(-1,1024),a[2],a[3],np.hstack(a[4:6]),
                          a[6:9].reshape(-1,1024),a[9:12].reshape(-1,1024),np.hstack(a[12:15])]):
        check=archive[7*l+i]
        assert (l,*w.shape,w.min(),w.max())==tuple(int(check[k]) for k in ("layer","rows","cols","lo","hi"))
        sha.update(w.tobytes())
    for label,w in [("qkv",a[:4].reshape(-1,1024)),("o",np.hstack(a[4:6])),
                    ("gu",a[6:12].reshape(-1,1024)),("down",np.hstack(a[12:15]))]:
        matrix(label,l,w,1264,[("-field",U,11 if w.shape[1]==1024 else 5)])
assert sha.hexdigest()=="2ae235a7f057ecdb56d771bf75d6d03079ae15331d241546b332900fdb01db6b"
save("census",census)
save("bounds",bounds)
print("All 196 body matrices checked",flush=True)
for name in sorted({r["name"] for r in bounds}):
    group=[r for r in bounds if r["name"]==name]
    item=group[0]
    for slots in ([1,24] if item["components"]==1 else [1]):
        price(name,item["n"],item["m"],len(group),item["R"],max(r["max_k"] for r in group),
              item["components"],slots)
routed()
save("catalog",costs)
save("moment",summary)
if declines:
    save("declines",declines)
print("Catalogs",len(cache),"declines",len(declines),"uses",len(costs))

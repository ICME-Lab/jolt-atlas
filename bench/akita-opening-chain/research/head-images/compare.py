"""I0305. Conditional matrix widths, signed catalog checks, and integer head expansions."""
import csv
import hashlib
import math
import random
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

if not __debug__:
    raise RuntimeError("assertions required")
model, akita, exe, out = map(Path, sys.argv[1:])
results = Path(__file__).resolve().parents[2] / "results"
out.mkdir(exist_ok=True, parents=True)


def read(name):
    with (results / name).open() as f:
        return list(csv.DictReader(f))


def save(name, data):
    if not data:
        return
    with (out / (name+".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def ceil(a,b):
    return (a+b-1)//b


def pad(a):
    return 1<<(a-1).bit_length()


def check_carry():
    rng = random.Random(3022142)
    p = 2**64-59
    def expand(z):
        v = [1]
        for a,b in z:
            v = [k*a%p for k in v]+[k*b%p for k in v]
        return v
    data = []
    for d in range(12):
        D = 1<<d
        x,y = [[(1-h,h) for h in (rng.randrange(p) for _ in range(d))] for _ in range(2)]
        X,Y = expand(x),expand(y)
        # Independent integer convolution with enough bits for every coefficient.
        z = int.from_bytes(b"".join(v.to_bytes(18,"little") for v in X),"little")
        w = int.from_bytes(b"".join(v.to_bytes(18,"little") for v in Y),"little")
        buf = (z*w).to_bytes(36*D,"little")
        coeff = [int.from_bytes(buf[j:j+18],"little") for j in range(0,len(buf),18)]
        assert (p-1)**2*D < 2**144
        for r in (None,0,p-1,rng.randrange(p)):
            if r is None:
                t = [(rng.randrange(p),rng.randrange(p)) for _ in range(d)]
            else:
                t = [(1,pow(r,1<<i,p)) for i in range(d)]
            T = expand(t)
            for c in (0,1):
                direct = sum(k*T[(i+c)%D]*(1 if i+c<D else -1) for i,k in enumerate(coeff))%p
                a,b = 1-c,c
                for (u,v),(j,k),(h,l) in zip(x,y,t):
                    P,Q,R = u*j,u*k+v*j,v*k
                    a,b = ((a*(P*h+Q*l)+b*P*l)%p,(a*R*h+b*(Q*h+R*l))%p)
                assert direct==(a-b)%p
            if r is not None:
                assert T==[pow(r,i,p) for i in range(D)]
                vals = T+[-v for v in T]
                dot = sum(j*k for j,k in zip(T,X))%p
                wrap = 1+pow(r,D,p)
                for j in range(D):
                    assert dot==sum(k*l for k,l in zip(X,vals[j:j+D]))%p
                    dot = (r*dot-wrap*X[D-1-j])%p
            data.append(dict(D=D, mask="independent" if r is None else r,
                             contractions=2,adjoints=0 if r is None else D, mismatches=0))
    save("carry",data)


def qwen_stats():
    rows = read("qwen3-fold/weight-keys.csv")[28:38]
    gain = np.fromfile(model/"model",dtype="<i4",count=1024,offset=28*9216).astype("i8")
    assert len(gain)==1024 and np.abs(gain).max()<=2**18
    cap = ((2**29+2**22)*np.abs(gain)+2**23)//2**24
    digest = hashlib.sha256()
    norms, freq = [], []
    assert (326*int(np.abs(gain).max()))**2*1024 < 2**63
    for l,row in enumerate(rows,28):
        assert int(row["shard"])==l
        n = int(row["real"])//1024
        w = np.memmap(model/f"w{l:02}.i16",mode="r",dtype="<i2",shape=(16384,1024))
        assert not np.any(w[n:])
        w = w[:n]
        assert w.min()==int(row["min"]) and w.max()==int(row["max"])
        assert int(np.count_nonzero((w<-128)|(w>127)))==int(row["high_nonzero"])
        digest.update(w.tobytes())
        for i in range(0,n,1024):
            v = np.abs(w[i:i+1024].astype("i8"))
            score = np.square(v*gain).sum(axis=1)
            box = (v*cap).sum(axis=1)
            one = v.sum(axis=1)
            mixed = [(math.isqrt(int(g)*16384)+int(b))//2 for g,b in zip(score,one)]
            norms.extend(zip(box.tolist(),mixed,one.tolist()))
            keys = v + 327*np.arange(len(v))[:,None]
            freq.append(np.bincount(keys.ravel(),minlength=len(v)*327).reshape(-1,327).astype("u2"))
    hist=np.vstack(freq)
    assert len(hist)==len(norms)==151936 and np.all(hist.sum(1)==1024)
    score=max(min(a,b) for a,b,_ in norms)
    record = dict(digest=digest.hexdigest(),gain=hashlib.sha256(gain.astype("<i4").tobytes()).hexdigest(),
                  gain_max=int(np.abs(gain).max()),feature_cap=int(cap.max()),row_l1=max(z for _,_,z in norms),
                  independent=max(a for a,_,_ in norms),energy=max(b for _,b,_ in norms),score=score)
    save("qwen",[record])
    return hist,score,int(cap.max())


def geometry():
    table=akita/"crates/akita-params/src/sis/generated_sis_table/q64.rs"
    assert hashlib.sha256(table.read_bytes()).hexdigest()=="64e309d2e0aed6734d0456f437af0b936cea1ce7f621e318cb028e019d381dd6"
    profile={}
    for D,key,values in re.findall(r"\((\d+), (\d+)\) => Some\(&\[([0-9, ]+)\]\)",table.read_text()):
        cutoffs=[int(x) for x in values.split(", ")]
        if int(key)>255:
            profile.setdefault(int(D),{})[int(key)]=cutoffs
    assert len(profile)>=5
    with table.with_name("policy_audit.csv").open() as f:
        verified=set()
        cuts={}
        for row in csv.DictReader(f):
            if row["modulus_profile"]!="q64" or int(row["coeff_linf_bound"])<=255:
                continue
            D,key,rank=(int(row[k]) for k in ("d","coeff_linf_bound","rank"))
            assert row["policy"]=="Quantum169BitADPS16"
            assert D*rank==int(row["scalar_n"])
            cuts[D*rank,key]=min(cuts.get((D*rank,key),10**30),D*int(row["max_width"]))
            verified.add((D,key,rank))
    assert len(verified)==sum(len(a) for t in profile.values() for a in t.values())
    for D,key,rank in verified:
        assert profile[D][key][rank-1]==cuts[D*rank,key]//D
    return profile


def rank_rows(profile, case, n,m,B):
    for D,by_cap in sorted(profile.items()):
        q=ceil(n,D)
        key=min((b for b in by_cap if b>=B),default=None)
        if not key:
            continue
        for h,limit in enumerate(by_cap[key],1):
            if q<=limit:
                a=8*h*D*q
                t=8*h*D*m
                yield dict(case=case,n=n,m=m,beta=B,D=D,q=q,table_cap=key,rho=h,cutoff=limit,
                           rank_words=h*D,A=a,T=t,joint=t+a,signed_W=2*n*m)
                break


def digits(c,maxval):
    k=1
    while (2*c+1)**k < 2*maxval+1:
        k+=1
    return k


def expanded(case,n,m,M,xmax,hist):
    # A fixed digit list for W. Different rows may assign their units to different copies.
    for c in [1,2,3,4,5,6,7,8,10,12,16,20,24,31,42,63]:
        r=2*c+1
        dw,dx=digits(c,M),digits(c,xmax)
        t=np.arange(M+1,dtype="i8")
        a=np.zeros((M+1,dw+dx-1),dtype="i8")
        for _ in range(dw):
            upper=(t+c)//r
            digit=t-r*upper
            assert np.abs(digit).max()<=c
            a[:,_:_+dx]+=np.abs(digit)[:,None]
            t=upper
        assert not t.any()
        uniform=m*a.max(axis=0)
        if hist is None:
            masses=uniform
        else:
            assert int(a.max())*m<2**52
            masses=np.zeros_like(uniform)
            for start in range(0,n,4096):
                val=hist[start:start+4096].astype("f8")@a.astype("f8")
                masses=np.maximum(masses,val.max(axis=0).astype("i8"))
            assert np.all(masses<=uniform)
        N=32767//c
        copies=(masses+N-1)//N
        assert np.all(masses<=copies*N) and np.all(masses>(copies-1)*N)
        planes=int(copies.sum())
        yield dict(case=case,radix=r,w_digits=dw,x_digits=dx,capacity=N,
                   uniform_planes=int(((uniform+N-1)//N).sum()),planes=planes,output_B=2*planes*n,
                   products=n*m*dw*dx,peak=" ".join(map(str,masses)),copies=" ".join(map(str,copies)))


observed={}
failures=[]
def catalog(width,log,count):
    key=width,log,count
    if key not in observed:
        res=subprocess.run([exe,*map(str,key)],capture_output=True,text=True,timeout=900)
        if res.returncode:
            failures.append(dict(bits=width,log=log,count=count,reason=res.stderr.splitlines()[-1][:160]))
            observed[key]=None
        else:
            row,=csv.reader(res.stdout.splitlines())
            assert row[:4]==["trace","1",str(log),str(count)]
            fields="digits partials packed images responses first recursive setup commitment_B payload_B catalog_B".split()
            item=dict(zip(fields,map(int,row[4:-1]),strict=True))
            item.update(geometry=row[-1])
            w,D,S,P,b,d,B,h,_,_=map(int,row[-1].split("/"))
            assert w==count and (D*P*b)==1<<log and item["digits"]==d*count*(1<<log)
            assert w*b*D*h==item["images"]
            observed[key]=dict(bits=width,log=log,count=count,source_B=(2<<log)*count,**item)
    return observed[key]


def price(case,n,m,bits,ranks,options,nz):
    for j in range(min(30-(pad(n).bit_length()-1), (m-1).bit_length())+1):
        plan=catalog(bits,(n-1).bit_length()+j,ceil(m,1<<j))
        if plan:
            yield dict(case=case,form="W",D=0,rho=0,C=1<<j,**plan)
    for price in ranks:
        D=price["D"]
        row_bits=(price["rank_words"]-1).bit_length()
        for j in range((price["q"]-1).bit_length(),(max(m,price["q"])-1).bit_length()+1):
            for bits in (16,13):
                polys=ceil(64,bits)*(ceil(m,1<<j)+1)
                plan=catalog(bits,row_bits+j,polys)
                if plan:
                    yield dict(case=case,form="TA",D=D,rho=price["rho"],C=1<<j,**plan)
    selected={}
    for c in options:
        if not any(t["x_digits"]<=c["x_digits"] and t["planes"]<=c["planes"] and
                   (t["planes"],t["x_digits"])!=(c["planes"],c["x_digits"]) for t in options):
            selected.setdefault((c["x_digits"],c["planes"]),c)
    for (dx,z),c in selected.items():
        for batch in [1,24]:
            for j in range((z-1).bit_length()+1):
                log=(n-1).bit_length()+j
                plan=catalog(16,log,batch*ceil(z,1<<j))
                if plan:
                    _,D,_,P,_,d,B,h,_,_=map(int,plan["geometry"].split("/"))
                    hops=dx*ceil(nz,D*P)
                    assert hops*D*P>=dx*nz
                    layouts.append(dict(case=case,radix=c["radix"],batch=batch,planes=z,x_digits=dx,
                                        eligible=int(d==1 and B==16),block=D*P,
                                        min_image_B=8*D*h*hops,max_image_B=8*plan["images"]*m*dx//batch,
                                        sent_B=8*plan["images"],**plan))


check_carry()
profile=geometry()
hist,score,cap=qwen_stats()
wh=next(r for r in read("low-bit-operators/widths.csv") if r["source"]=="Wh")
assert int(wh["count"])==202048*5120 and int(wh["max_width"])==13
heads=[]
inputs=[("qwen",151936,1024,326,cap,score,1024,hist,int(hist[:,1:].sum())),
        ("maverick",202048,5120,4096,2047,5120*2047*4096,1,None,int(wh["nonzero"]))]
actual=[]
shapes=[]
variants=[]
for case,n,m,bound,xmax,M,step,data,nz in inputs:
    w=(2*M+step-1).bit_length()
    G=(1<<w)-1+step
    beta=2*M+G
    assert case!="maverick" or beta==223296356352
    heads.append(dict(case=case,n=n,m=m,max_abs=bound,xmax=xmax,score=M,divisor=step,
                      gap_bits=w,adjusted_gap=G,beta=beta,nonzero=nz))
    actual.extend(rank_rows(profile,case,n,m,beta))
    shapes.append((case,n,m))
    variants.extend(expanded(case,n,m,bound,xmax,data))
save("heads",heads)
save("ranks",actual)
save("planes",variants)
shapes.extend((r["shape"],int(r["n"]),int(r["m"])) for r in read("orbit-prices/inputs.csv"))
curves=[]
for case,n,m in shapes:
    for w in (8,12,16,20,24,28,32,36,38,40):
        options=list(rank_rows(profile,case,n,m,2**w-1))
        if options:
            curves.append(min(options,key=lambda r:r["joint"]))
save("scaling",curves)
print("Moments, conditional ranks, exact coefficient capacities and carry checks ready",flush=True)
layouts=[]
priced=[]
for case,n,m,bound,xmax,M,step,data,nz in inputs:
    rows=[row for row in actual if row["case"]==case]
    assert rows
    costs=list(price(case,n,m,10 if case=="qwen" else 13,rows,
                     [c for c in variants if c["case"]==case],nz))
    priced.extend(costs)
    save("plans",priced)
    save("derived",layouts)
    save("declined",failures)
    print(case,len(costs),len(layouts),len(failures),flush=True)
assert all(v["max_image_B"]>=v["min_image_B"] for v in layouts)
print("Distinct catalog requests",len(observed))

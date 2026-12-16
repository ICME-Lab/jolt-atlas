"""I0495. Partial row prescriptions for the exact Q10 mean."""
import sys,csv,hashlib
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/"research/attention"))
from measure import public,clipped_dot
out=base/"results/mean-patterns"
old=list(csv.DictReader((out.parent/"sparse-mean/prices.csv").open()))
B=65536
allbits=(1<<128)-1
def save(name,rows):
    with (out/(name+".csv")).open("w") as f:
        w=csv.DictWriter(f,rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
def pack(x):
    return np.ascontiguousarray(np.packbits(x,axis=1,bitorder="little")).view("<u8")
def asbits(words):
    return np.unpackbits(words.view("u1"),axis=1,bitorder="little")
def aswords(seq):
    return np.frombuffer(b"".join(n.to_bytes(16,"little") for n in seq),dtype="<u8").reshape(-1,2)
def walsh(k):return sum(1<<j for j in range(128) if (j&k).bit_count()&1)
fixed=[walsh(k) for k in range(128)]
def fit(jobs,start,orient):
    # mask zero is fixed. Untouched sites in every new entry are free.
    yes=start.copy()
    no=[allbits^m for m in start]
    assign=[]
    for _,row,p,q in jobs:
        for k in range(1,len(yes)):
            if not (p&no[k] or q&yes[k]):
                sign=0
                break
            if orient and not (p&yes[k] or q&no[k]):
                sign=1
                break
        else:
            k,sign=len(yes),0
            yes.append(0);no.append(0)
        if sign:p,q=q,p
        yes[k]|=p;no[k]|=q
        assign.append((row,k,sign))
    assert all(not (a&b) for a,b in zip(yes,no))
    return yes,assign
def solve(case,tag,lo,hi,A,Y,stats,layouts,bank):
    rows=len(Y)
    # At a site in hi, the selected offset must be a. In lo it must be zero.
    lower=lo.any(axis=1);upper=hi.any(axis=1)
    selected=np.flatnonzero(lower&upper)
    jobs=[]
    for i in selected.tolist():
        p=int.from_bytes(hi[i],"little")
        q=int.from_bytes(lo[i],"little")
        assert p and q and not (p&q)
        jobs.append((-(p|q).bit_count(),i,p,q))
    jobs.sort()
    assert int((~(lower&upper)).sum())==rows-len(jobs)
    w=np.fromiter((((i*347+113)%509)-254 for i in range(rows)),np.int64)
    # Two order controls and fixed Walsh characters with an adaptive tail.
    for mode,queue,initial,orient in [
        ("fixed",jobs,fixed,True),("forward",sorted(jobs,key=lambda x:x[1]),[0],True),
        ("one_orientation",jobs,[0],False),("pair",jobs,[0],True)]:
        patterns,assign=fit(queue,initial,orient)
        m=len(patterns)
        assert m<=65536
        ids=np.zeros(rows,dtype="<i4")
        flip=upper.copy()
        for i,k,s in assign:
            ids[i]=k;flip[i]=s
        words=aswords(patterns)
        off=words[ids]
        pred=off.copy()
        pred[flip]=~pred[flip]
        assert not np.any(hi&~pred) and not np.any(lo&pred)
        u,v=np.where(flip,A,0),np.where(flip,0,A)
        assert np.all((0<=u)&(u<B)&(0<=v)&(v<B)) and np.array_equal(u+v,A)
        # Dense projection of the actual choices and a small weighted histogram.
        f=asbits(words).astype("i8")@feature
        bins=np.zeros(m,dtype="i8")
        np.add.at(bins,ids,w*(v-u))
        target=w@(Y-u*feature.sum())-bins@f
        direct=0
        for j in range(0,rows,8192):
            r=slice(j,j+8192)
            direct+=int(w[r]@(Y[r]-A[r]*(asbits(pred[r]).astype("i8")@feature)))
        assert direct==int(target)
        used=np.bincount(ids,minlength=m)
        extra=m-len(initial)
        unfit=int(used[len(initial):].sum())
        layouts.append(dict(case=case,tag=tag,mode=mode,rows=rows,nonuniform=len(jobs),
            max_forced=-jobs[0][0] if jobs else 0,extra=extra,size=m,active=int((used>0).sum()),
            residual_rows=unfit,public_bytes=extra*16,weighted=rows,late_bytes=16*m,
            direct_words=8*rows,control=direct,
            sha256=hashlib.sha256(ids.astype("<i4").tobytes()+flip.tobytes()).hexdigest()))
        if mode=="pair":
            for k,p in enumerate(patterns):
                bank.append(dict(case=case,tag=tag,index=k,uses=int(used[k]),bits=f"{p:032x}"))
            ref=next(r for r in old if r["case"]==case)
            ordinary=(5 if tag=="half" else 2)*rows
            original=int(ref["previous"])-int(ref["original"])
            stats.append(dict(case=case,tag=tag,rows=rows,forced=int(asbits(hi|lo).sum()),
                mandatory=len(jobs),m=m,public=16*extra,late=16*m,early_words=(4 if tag=="half" else 3)*rows,
                row_checks=ordinary,range_total=original+128*rows+ordinary,weighted=rows,
                direct_weighted=8*rows,previous_public=int(ref["bytes"])))
feature=(np.arange(128,dtype=np.int64)*109+57)%257-128
stats=[];layouts=[];bank=[]
for info in old:
    case=info["case"]
    logs={k:[] for k in ("half","double")}
    for layer,t,q,k,v,lookup,_ in public(Path(sys.argv[1]),case):
        mask=np.tri(t,dtype=bool)
        for h in range(16):
            score=clipped_dot(q[:,h],k[:,h//2].T)
            gap=np.where(mask,np.where(mask,score,-2**62).max(axis=1,keepdims=True)-score,-1)
            wt=np.where(mask,lookup[(gap>>20).clip(0,4095)],0)
            d=wt.sum(axis=1,keepdims=True)
            n=clipped_dot(wt,v[:,h//2])
            o=(2*n+d)//(2*d)
            H=2*n+d-2*d*o
            assert np.all((127<=d)&(d<B)) and np.all(abs(n)<=d*(2**23))
            assert np.all((0<=H)&(H<2*d))
            for tag,m,x in [("half",d,H//2),("double",2*d,H)]:
                rho=(B-1)//m+1
                a=rho*m-B
                Y=rho*x
                assert np.all((a>=0)&(a<B)) and np.all((Y>=0)&(Y<B+a))
                logs[tag].append((pack(Y<a),pack(Y>=B),a[:,0],Y@feature))
    for tag,items in logs.items():
        data=[np.concatenate(v) for v in zip(*items,strict=True)]
        if tag=="double":
            i,j=data[:2]
            assert int(np.minimum(asbits(i).sum(axis=1),asbits(j).sum(axis=1)).sum())==int(info["even"])
        solve(case,tag,*data,stats,layouts,bank)
        print(case,tag,stats[-1]["m"],stats[-1]["mandatory"],flush=True)
    for name,rows in (("prices",stats),("layouts",layouts),("bank",bank)):save(name,rows)

"""I0490. Exact cyclic and ordinary Down sums on the square mask of O0201."""
import csv, sys, ctypes as ct
from pathlib import Path
from hashlib import sha256
import numpy as np
base=Path(__file__).resolve().parents[2]
out=base/"results/integer-cubic"
src,lib=map(Path,sys.argv[1:])
def read(p):return list(csv.DictReader((out.parent/p).open()))
def dump(p,rows):
    with (out/(p+".csv")).open("w") as f:
        w=csv.DictWriter(f,rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
def load(k,shape,t):return np.memmap(src/k,t,"r",shape=shape)
k,N=1024,3072
fixed=read("answer-proof/fixed.csv")
prior=[r for r in read("swiglu-quality/items.csv") if r["mode"]=="v16"]
assert len(fixed)==len(prior)==64
fold=sorted(range(64),key=lambda i:fixed[i]["input_sha256"])
assert len(set(r["input_sha256"] for r in fixed))==64
panels=[]
for i in fold:
    t=int(fixed[i]["inputs"])
    x=load(f"h-{i}",(28,t,k),"<i2")
    y=load(f"y-{i}",(28,t,k),"<i4")
    assert sha256(x).hexdigest()==prior[i]["h_sha256"] and sha256(y).hexdigest()==prior[i]["y_sha256"]
    panels.append((x,y))
train=sum(len(x[0]) for x,y in panels[:32])
test=sum(len(x[0]) for x,y in panels[32:])
assert train+test==22956
params=[load(s,(28,k),"<i4") for s in ("pre","pg","pu")]
params.extend(load(s,(28,N,k),"<i2") for s in ("g","u"))
params.append(load("d",(28,k,N),"<i2"))
ref=read("ffn-gram/weights.csv")
tab=np.fromfile(src/"lookup","<i4")
add=ct.CDLL(str(lib.resolve())).add
add.restype=None
add.argtypes=[ct.c_int]+[ct.c_void_p]*5
ops=ct.CDLL(str(lib.resolve()))
ops.fill.argtypes=[ct.c_int]*2+[ct.c_void_p]*8
ops.score.restype=None
ops.score.argtypes=[ct.c_int]*2+[ct.c_void_p]*7
def addr(*args):
    assert all(a.flags.c_contiguous for a in args)
    return [x.ctypes.data for x in args]
grid=[(40,14,9),(40,15,10),(40,16,10),(43,16,10),(44,16,10),(46,16,10),
      (48,16,9),(48,16,10),(48,17,10),(50,17,10),(52,18,10),(54,20,12),(56,20,12)]
B=1<<31
P=(1<<64)-59
def rn(w):
    assert np.isfinite(w).all() and np.max(abs(w))<2**50
    return np.ascontiguousarray(np.floor(w+.5).astype("i8"))
def weighted(v,w):
    assert np.max(abs(w).sum(axis=1))<2**21 and abs(v).max()<B*B
    t=w.astype(float).T
    lo=((v&(B-1)).astype(float)@t).astype("i8")
    hi=((v>>31).astype(float)@t).astype("i8")
    assert int(abs(hi).max())*B+int(abs(lo).max())<2**63
    return hi*B+lo
def exact(v,w):
    assert int(abs(w).sum(axis=1).max())*int(abs(v.astype("i4")).max())<2**53
    x=v.astype(float)@w.astype(float).T
    assert abs(x).max()<2**31
    return np.ascontiguousarray(x.astype("i4"))
def pair(w,k):
    return [(w+2**(k-1))>>k,((w+2**(k-1)+2**63)%P>>k)-2**(63-k)]
def calibrate():
    m=np.zeros((N,9,9))
    add(train,*addr(side[:train],G[:train],U[:train],tab,m))
    q=np.sum(d.astype(float)**2,axis=0)
    v=np.zeros((N,9))
    v[:,1]=.5
    v[:,8]=-1
    t=m[:,[0,2]]
    R=t[:,:,[0,2]]
    y=-np.einsum("ijk,ik->ij",t,v)
    f=np.sqrt(np.maximum(R.diagonal(axis1=1,axis2=2),1e-24))
    mat=R/f[:,None,:]/f[:,:,None]+np.eye(2)*1e-6
    v[:,[0,2]]=np.linalg.solve(mat,(y/f)[:,:,None])[:,:,0]/f
    cost=np.maximum(0,np.einsum("ij,ijk,ik->i",v,m,v))*q
    ids=np.argsort(cost,kind="stable")
    saved=next(r["sha"] for r in read("cubic-read/layers.csv") if r["mode"]=="square"
               and int(r["layer"])==layer and r["n"]=="1024")
    assert sha256(ids[:k].astype("<i4")).hexdigest()==saved
    return v[ids[:k]],ids[:k],ids[k:]
rows=[]
names="joint cyclic split split_cyclic max_joint max_cyclic max_split max_split_cyclic wrap part_wrap changes peak part_peak".split()
for layer in [0,4,8,12,16,20,22,27]:
    tag=sha256()
    for a in params:tag.update(a[layer])
    assert tag.hexdigest()==ref[layer]["hash"]
    pre,pg,pu,g,u,d=[a[layer].astype("i8") for a in params]
    h=np.vstack([x[layer] for x,y in panels])
    target=np.vstack([y[layer] for x,y in panels[32:]])
    baseline=((target.astype(float)*4)**2).sum()
    energy=np.sum(h[:train].astype(float)**2,axis=0)/np.exp2(2*pre)
    axes=np.argsort(-energy,kind="stable")[:4]
    side=np.ascontiguousarray(h[:,axes]/np.exp2(pre[axes]+6))
    used=" ".join(map(str,axes))
    def proj(w):
        assert float(np.max(abs(h.astype("i4"))))*int(abs(w).max())*k<2**53
        dest=np.empty((train+test,N),dtype="i4")
        wt=w.astype(float).T
        for l in range(0,len(h),768):
            y=h[l:l+768].astype(float)@wt
            assert abs(y).max()<2**31
            dest[l:l+len(y)]=y
        return dest
    G=proj(g<<pg)
    U=proj(u<<pu)
    coef,ids,keep=calibrate()
    held=h[train:]
    baseval=int(np.sum(target.astype("i8")**2))
    assert baseval==baseline/16
    step=512
    kept=np.empty((test,k),"i8")
    for i in range(0,test,step):
        sl=slice(train+i,min(train+i+step,train+test))
        a=(G[sl]+32)>>6
        label=np.where(a<-16384,0,np.where(a>16384,np.minimum(a,32768),tab[np.clip(a,-16384,16384)+16384]))
        v=U[sl].astype("i8")*label
        other=weighted(v[:,keep],d[:,keep])
        old=weighted(v[:,ids],d[:,ids])
        assert int(abs(other).max())+int(abs(old).max())+2**31<2**63
        assert np.array_equal((other+old+2**31)>>32,target[i:i+step])
        kept[i:i+step]=other
    del G,U,v,other,old,a,label
    for shift,up,down in grid:
        r=shift+10-up-down
        wd=rn(d[:,ids]*2.**(down-12))
        assert np.max(abs(wd).sum(axis=1))<2**21
        wt=wd.astype(float).T
        wu=rn((u[ids]<<pu)*2.**(up-20))
        J=exact(held,wu)
        for kind in ("fixed","curve"):
            c0=coef[:,2]
            scale=np.sqrt(abs(c0)*2.**r) if kind=="curve" else np.full(k,2.**((r-3)//2))
            scale=np.where(scale==0.,65536.,scale)
            wg=rn((g[ids]<<pg)*(scale[:,None]/65536))
            a,b,c=[rn(coef[:,l]*2.**r/scale**l) for l in range(3)]
            if kind=="curve":assert np.array_equal(c,np.sign(c0))
            q=int(abs(wg).sum(axis=1).max())
            assert q*int(np.max(abs(held.astype("i4"))))<2**53
            budget=max(abs(a).max().item(),abs(b).max().item()*2**31,abs(c).max().item()*2**62)
            assert 3*budget*int(abs(J).max())<2**113
            digest=sha256()
            for v in (wg,wu,wd,a,b,c):digest.update(v)
            log=np.zeros(13,"i8")
            out0=np.empty((2,6),"i8")
            for i in range(0,test,step):
                X=held[i:i+step]
                Q=exact(X,wg)
                V=J[i:i+step]
                w=[np.empty(Q.shape) for _ in range(3)]
                used=ops.fill(len(X),k,*addr(Q,V,a,b,c,*w))
                parts=[np.ascontiguousarray(t@wt) if l<2 or used else t for l,t in enumerate(w)]
                ops.score(X.size,shift,*addr(kept[i:i+step],target[i:i+step],*parts,log,out0))
                for p,j in enumerate((0,-1)):
                    A,B0,C,D,G0,W=[t.astype(object) for t in (a,b,c,wd[j],Q[j],V[j])]
                    assert np.array_equal(G0,wg.astype("i8")@X[j].astype("i8"))
                    assert np.array_equal(W,wu.astype("i8")@X[j].astype("i8"))
                    z=int((W*(A+G0*(B0+C*G0)))@D)
                    rem=int(kept[i:i+step][j,j])
                    ref0=pair(z+(rem<<(shift-32)),shift)+pair(z,shift)+[pair(rem,32)[0],int(target[i:i+step][j,j])]
                    assert list(out0[p])==ref0,(layer,shift,up,down,i,p,ref0,out0[p])
            rows.append(dict(layer=layer,kind=kind,k=shift,up=up,down=down,label=r,n=test*k,base=baseval,
                **dict(zip(names,map(int,log))),gate_zero=int(np.sum(wg==0)),up_zero=int(np.sum(wu==0)),
                no_curve=int(np.sum(c==0)),gate_max=int(abs(wg).max()),up_max=int(abs(wu).max()),
                down_max=int(abs(wd).max()),sha=digest.hexdigest()))
        print(layer,shift,up,down,"%.4f"%((log[0]/baseval)**.5),int(log[8]),int(log[9]),flush=True)
        dump("layers",rows)
summary=[]
for shift,up,down in grid:
    for kind in ("fixed","curve"):
        group=[r for r in rows if (r["k"],r["up"],r["down"],r["kind"])==(shift,up,down,kind)]
        def whole(s):return sum(r[s] for r in group)
        summary.append(dict(kind=kind,k=shift,up=up,down=down,n=whole("n"),
            **{s:(whole(s)/whole("base"))**.5 for s in names[:4]},
            **{s:max(r[s] for r in group)/1024 for s in names[4:8]+names[-2:]},
            **{s:whole(s) for s in names[8:11]},
            gate_zero=whole("gate_zero")/(k*k*len(group)),no_curve=whole("no_curve"),
            up_zero=whole("up_zero")/(k*k*len(group)),
            maxbits=max(int(r[s]).bit_length() for r in group for s in ["gate_max","up_max","down_max"])))
dump("summary",summary)

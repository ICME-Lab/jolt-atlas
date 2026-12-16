"""I0488. Distributional test on stored v16 inputs, split by complete request."""
import csv, sys, ctypes as ct
from pathlib import Path
from hashlib import sha256
import numpy as np
base=Path(__file__).resolve().parents[2]
out=base/"results/cubic-read"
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
dump("split",[dict(index=i,group="fit" if j<32 else "held",positions=fixed[i]["inputs"],
                   sha=fixed[i]["input_sha256"]) for j,i in enumerate(fold)])
params=[load(s,(28,k),"<i4") for s in ("pre","pg","pu")]
params.extend(load(s,(28,N,k),"<i2") for s in ("g","u"))
params.append(load("d",(28,k,N),"<i2"))
ref=read("ffn-gram/weights.csv")
tab=np.fromfile(src/"lookup","<i4")
add=ct.CDLL(str(lib.resolve())).add
add.restype=None
add.argtypes=[ct.c_int]+[ct.c_void_p]*5
models={"label":([0],0.),"bilinear":([0,1],0.),"half":([0],.5),
        "square":([0,2],.5),"pair":([0,2,3],.5),
        "axes":([0,2,3,4,5,6,7],.5),"free":(list(range(8)),0.)}
rows=[]
checks=[]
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
    def moments(sl):
        m=np.zeros((N,9,9))
        code=[side[sl],G[sl],U[sl],tab,m]
        assert all(x.flags.c_contiguous for x in code)
        add(len(code[0]),*(x.ctypes.data for x in code))
        return m
    fit,held=moments(slice(0,train)),moments(slice(train,None))
    q=np.sum(d.astype(float)**2,axis=0)
    weight=fit[:,8,8]@q
    held0=held[:,8,8]@q
    def cost(v,z):
        return np.maximum(0,np.einsum("ij,ijk,ik->i",v,z,v))*q
    bank={}
    for mode,(which,half) in models.items():
        v=np.zeros((N,9))
        v[:,1]=half
        v[:,8]=-1
        t=fit[:,which]
        R=t[:,:,which]
        B=-np.einsum("ijk,ik->ij",t,v)
        factor=np.sqrt(np.maximum(R.diagonal(axis1=1,axis2=2),1e-24))
        mat=R/factor[:,None,:]/factor[:,:,None]+np.eye(len(which))*1e-6
        v[:,which]=np.linalg.solve(mat,(B/factor)[:,:,None])[:,:,0]/factor
        assert np.isfinite(v).all()
        bank[mode]=(v,cost(v,fit),cost(v,held))
    for mode,(v,f,tr) in bank.items():
        ids=np.argsort(f,kind="stable")[:1024]
        errs=np.empty((test,1024))
        co=v[ids]
        for start in range(0,test,512):
            sl=slice(train+start,min(train+test,train+start+512))
            r=G[sl][:,ids]
            up=U[sl][:,ids].astype(float)/2**20
            gate=r.astype(float)/65536
            a=(r+32)>>6
            lab=np.where(a<-16384,0,np.where(a>16384,np.minimum(a,32768),
                                         tab[np.clip(a,-16384,16384)+16384]))/1024
            p=co[:,1]+gate*co[:,2]+up*co[:,3]+side[sl]@co[:,4:8].T
            errs[start:start+len(r)]=up*(co[:,0]+gate*p-lab)
        direct=np.sum(errs*errs,axis=0)*q[ids]
        np.testing.assert_allclose(direct,tr[ids],rtol=1e-6,atol=1e-6*max(direct.mean(),1))
        for n in [64,256,1024]:
            ix=ids[:n]
            diag=tr[ix].sum()
            output=errs[:,:n]@d[:,ix].T
            sums=np.einsum("ij,ij->i",output,output)
            joint=sums.sum()
            peak=float(np.max(np.abs(output)))/4096
            rows.append(dict(layer=layer,mode=mode,n=n,axes=used,fit=weight,held=held0,
                fit_diag=f[ix].sum(),diag=diag,joint=joint,base=baseline,
                relative=(joint/baseline)**.5,local=diag/held0,peak=peak,
                top10=np.sort(tr[ix])[-10:].sum()/diag,high=np.max(sums)/joint,
                same_bilinear=bank["bilinear"][2][ix].sum(),same_zero=held[ix,8,8]@q[ix],
                coeff=np.max(abs(co[:n,:8])),sha=sha256(ix.astype("<i4")).hexdigest()))
            if mode in ("pair","axes","free"):
                checks.append(dict(layer=layer,mode=mode,n=n,
                    high_mask=ix[np.argmax(tr[ix])],highest=tr[ix].max(),lowest=tr[ix].min()))
    print(layer,used," ".join(f"{a['mode']}={a['relative']:.4f}" for a in rows if a['layer']==layer and a['n']==1024),flush=True)
summary=[]
for mode in models:
    for n in [64,256,1024]:
        group=[r for r in rows if r["mode"]==mode and r["n"]==n]
        def whole(s):return sum(r[s] for r in group)
        summary.append(dict(mode=mode,n=n,fit=whole("fit_diag")/whole("fit"),
            eval_diag=whole("diag")/whole("held"),relative=(whole("joint")/whole("base"))**.5,
            median=float(np.median([r["relative"] for r in group])),
            versus_bilinear=whole("diag")/whole("same_bilinear"),
            versus_zero=whole("diag")/whole("same_zero"),peak=max(r["peak"] for r in group),
            joint_ratio=whole("joint")/whole("diag")))
dump("layers",rows)
dump("summary",summary)
dump("concentration",checks)

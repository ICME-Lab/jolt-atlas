"""I0477. Compare head scales on one identical frozen input trace."""
import csv
import ctypes as ct
import hashlib
import sys
from pathlib import Path
import numpy as np
from plan import P, L, base, out, bounds, cells, eps, lattice, save, table

root, raw, lib = map(Path,sys.argv[1:])
get = bounds.model(raw)
rows = ct.CDLL(str(lib.resolve())).rows
a = np.ctypeslib.ndpointer(dtype="<f8",flags="C")
rows.argtypes = [ct.c_int64,np.ctypeslib.ndpointer(dtype="<i8",flags="C"),a,a,a]
rows.restype = None
arms = [u+"-"+v for u in ("mixed","full","lattice") for v in ("fixed","switch")]
plan = {(int(r["layer"]),r["role"],int(r["head"])):r for r in csv.DictReader((out/"plan.csv").open())}
mixed = {(p["layer"],p["role"],p["head"]):p for p in cells.schedule()}
maxR = max(int(p["cap"]) for p in plan.values())
ranges = list(table("full",0,maxR,eps))
# The frozen R is below P in all cases. Test the upper buckets separately.
cuts = list(table("even",0,P-1,eps//16))
keys, primes, lo, hi = (np.array(col,dtype=t) for col,t in zip(zip(*cuts),["i8","i8","u8","u8"]))
for k,q,l,u in ranges:
    for power in (4,16):
        for r in (l,u):
            if r >= power*P:
                continue
            # Any V² contribution in the small-K interval suffices for this test.
            ref = l//power
            for actual in (ref,min(P-1,r//power)):
                corr = r-power*actual
                assert (r%P-l)%P == r-l
                assert power*(actual-ref)+corr == l%power+(r-l)
                for miss in (-P,P):
                    assert (r+miss-corr)%power != 0

n = 1024
g0=np.array([[get(l,f"self_attn.{r}_norm") for r in "qk"] for l in range(28)]).reshape(28,2,2,64)
ratio=np.sqrt(np.linalg.norm(g0[:,1],axis=1)/np.linalg.norm(g0[:,0],axis=1))
gg=np.floor(g0*(256*26/16)*np.stack([ratio,1/ratio],axis=1)[:,:,None,:]+.5).astype("<i2")
assert hashlib.sha256(gg).hexdigest()=="607a8246d947f2831903f909257eec210fdf301502101012ebe4e901283262b9"
tau=64*np.sqrt(128)*(26/16)**2
ex=np.floor(np.exp(-np.arange(131072)/tau)*(1<<20)+.5).astype("<i8")
assert hashlib.sha256(ex.astype("<i4")).hexdigest()=="06cf5d742eeced84c544adc7de9af9fc9edefeefb221c74fa3855df5ff94ec94"
theta=np.arange(n)[:,None]*1e6**(-np.arange(0,128,2)/128)
co,si=(np.floor(256*f(theta)+.5).astype(np.int64) for f in (np.cos,np.sin))
active=np.tri(n,dtype=bool)
swap=np.arange(128)^64
info,stats=[],[]
old={(int(r["layer"]),int(r["head"])):r for r in csv.DictReader(
        (base/"results/head-cells/scores.csv").open()) if r["mode"]=="fixed"}


def heads(l,r,y):
    g=gg[l,int(r=="k")].astype(np.int64)
    A,B=np.hstack((co*g[0],co*g[1])),np.hstack((-si*g[1],si*g[0]))
    ys=y.astype(float)
    row=[]
    for h,w in enumerate(get(l,f"self_attn.{r}_proj").reshape(-1,128,1024)):
        p=mixed[l,r,h]
        special=plan.get((l,r,h))
        z=ys@w.T
        ref=(A*z+B*z[:,swap])/(128*np.sqrt(32*(z*z).sum(1)+4295)[:,None])
        outputs=[]
        for kind in ("mixed","full","lattice"):
            if kind!="mixed" and not special:
                outputs.extend(outputs[:2])
                continue
            b,d,nu=p["bits"],1,p["nu"]
            if kind=="full":
                b,nu=12,int(special["nu"])
            elif kind=="lattice":
                b,d,nu=12,int(special["D"]),int(special["lattice_nu"])
            W=lattice(w*(1<<b),d)
            assert abs(ys).max()*abs(W).max()*1024<2**53
            raw=(ys@W.T).astype(np.int64)
            assert ((raw.astype(float)**2).sum(1)<2**62).all()
            r2=(raw*raw).sum(1)+4295*4**b//32
            assert not (r2%d).any()
            idx=np.searchsorted(hi,r2.astype("u8"))
            k,q=keys[idx],primes[idx]
            assert k.max()<=nu and nu<=12 and ((r2>=lo[idx]) & (r2<=hi[idx])).all()
            if kind=="mixed":
                rv=r2
            elif kind=="full":
                D=int(special["a"])**2
                corr=r2-D*rv
                K=rv-lo[idx].astype(np.int64)//D
                assert abs(corr).max()<=int(special["correction_cap"])
                assert abs(K).max()<(1<<(int(special["signed_bits"])-1))
            for name,v in (("fixed",np.full(n,nu)),("switch",np.where(k<=7,min(nu,7),nu))):
                t=(1<<v)[:,None]
                val=(1<<(v-k))[:,None]*(((A+t//2)//t)*raw+((B+t//2)//t)*raw[:,swap])
                assert (abs(val)<=3334*q[:,None]).all()
                code=(val+q[:,None]//2)//q[:,None]
                outputs.append(code.astype(float))
                part=dict(layer=l,role=r,head=h,affected=int(special is not None),
                          mode=kind+"-"+name,sse=float(((code-ref)**2).sum()),
                          maxcode=int(abs(code).max()),high=int((k>7).sum()),maxk=int(k.max()),
                          maxR=int(r2.max()),maxN=int(abs(val).max()))
                info.append(part)
        row.append((ref,outputs,bool(special)))
    return row


def measure(l,h,x,y):
    ref=x[0]@y[0].T
    m=np.where(active,ref,-np.inf)
    p=np.exp((m-m.max(1,keepdims=True))/tau)
    pp=np.ascontiguousarray(p/p.sum(1,keepdims=True))
    for mode,q,k in zip(arms,x[1],y[1],strict=True):
        sc=np.ascontiguousarray(q@k.T)
        st=np.zeros(5)
        rows(n,ex,sc,pp,st)
        err=np.where(active,sc-ref,0)/tau
        if mode=="mixed-fixed":
            r=old[l,h]
            assert int(st[3])==int(r["max_gap"]) and abs(st[0]-float(r["tv"]))<1e-10
        stats.append(dict(layer=l,head=h,mode=mode,affected=int(x[2] or y[2]),
            sse=float((err*err).sum()),tv=st[0],worst=st[1],gap=int(st[3]),bad=int(st[4])))


for l,x in enumerate(bounds.states(root/"p1001","p1001")):
    g=np.floor(get(l,"input_layernorm")*1024+.5).astype(np.int64)
    y=bounds.normalize(x,g)
    qk,kk=(heads(l,r,y) for r in "qk")
    for h,query in enumerate(qk):
        measure(l,h,query,kk[h//2])
    print(l,max(a["gap"] for a in stats),flush=True)

summary=[]
for scope in ("all","affected"):
    for mode in arms:
        sel=lambda r:scope=="all" or r["affected"]
        core=[r for r in stats if sel(r) and r["mode"]==mode]
        ca=[r for r in info if sel(r) and r["mode"]==mode]
        if scope=="all" and not mode.startswith("mixed"):
            ca.extend(r for r in info if not r["affected"] and r["mode"]=="mixed-"+mode.split("-")[1])
        res=dict(mode=mode,scope=scope,heads=len(ca),query_heads=len(core),
                 rms=np.sqrt(sum(r["sse"] for r in ca)/(len(ca)*n*128)),
                 max_N=max(r["maxN"] for r in ca),max_R=max(r["maxR"] for r in ca),
                 high=sum(r["high"] for r in ca),max_k=max(r["maxk"] for r in ca),
                 score_rms=np.sqrt(sum(r["sse"] for r in core)/(len(core)*n*(n+1)//2)),
                 tv=sum(r["tv"] for r in core)/(len(core)*n),worst=max(r["worst"] for r in core),
                 max_gap=max(r["gap"] for r in core),bad=sum(r["bad"] for r in core))
        summary.append(res)
save("coordinates",info)
save("scores",stats)
save("summary",summary)

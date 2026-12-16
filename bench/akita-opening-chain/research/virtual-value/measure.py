"""I0481. One frozen input per layer. All causal Q/K/V pairs."""
import csv, sys, ctypes as ct, math, hashlib
from pathlib import Path
import numpy as np

base=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(base/"research"/f) for f in ("value-direction","guarded-pair","norm-lattice")]
from screen import J,q,contract,price,bounds,codes
from encode import encode
from plan import cells,lattice
root,model,caplib,masslib=map(Path,sys.argv[1:])
cl,ml=ct.CDLL(str(caplib.resolve())),ct.CDLL(str(masslib.resolve()))
ml.put.restype=ct.c_int64
get=bounds.model(model)
out=base/"results/virtual-value"
schedule={(int(p["layer"]),p["role"],int(p["head"])):p
          for p in csv.DictReader((base/"results/gram-cap/heads.csv").open())}
intervals=list(cells.cells(list(cells.good())))
low,high,keys,denoms=(np.array([p[k] for p in intervals],t) for k,t in
                zip(("lo","hi","k","q"),("u8","u8","i8","i8")))
n=1024
gg=np.array([[get(l,f"self_attn.{r}_norm") for r in "qk"] for l in range(28)]).reshape(28,2,2,64)
ratio=np.sqrt(np.linalg.norm(gg[:,1],axis=1)/np.linalg.norm(gg[:,0],axis=1))
gg=codes(gg*(26/16)*np.stack([ratio,1/ratio],axis=1)[:,:,None,:],256)
assert hashlib.sha256(gg.astype("<i2")).hexdigest()=="607a8246d947f2831903f909257eec210fdf301502101012ebe4e901283262b9"
theta=np.arange(n)[:,None]*1e6**(-np.arange(0,128,2)/128)
co,si=(codes(f(theta),256) for f in (np.cos,np.sin))
tau=64*math.sqrt(128)*(26/16)**2
tabs={b:np.floor(np.exp(-np.arange(131072)/tau)*(1<<b)+.5).astype("<i8")
      for b in (12,14,16,17,18,20)}
assert hashlib.sha256(tabs[20].astype("<i4")).hexdigest()=="06cf5d742eeced84c544adc7de9af9fc9edefeefb221c74fa3855df5ff94ec94"
live=np.tri(n,dtype=bool)
cost,quality,weights=[],[],[]


def save(name,items):
    with (out/(name+".csv")).open("w") as f:
        c=csv.DictWriter(f,items[0],lineterminator="\n")
        c.writeheader()
        c.writerows(items)


def rms(x,g,u):
    d=[int(v) for v in 4*(x*x).sum(1)+4295]
    h=(x+32768)>>16
    v=x-h*65536
    assert abs(h).max()<=127
    z=g.copy()
    a=np.zeros_like(x)
    mass=0
    s=2*u*q
    while z.any():
        b=np.where(z%2,2-z%4,0)
        mass+=abs(b)
        a+=np.array([bounds.nearest(s,e) for e in d])[:,None]*b
        z=(z-b)//2
        s*=2
    assert mass.max()<=5
    y=v*a
    i,j=np.nonzero(h)
    k=g[j]*h[i,j]
    y[i,j]+=np.sign(k)*np.array([bounds.nearest(2*u*q*65536*int(p),d[t]) for t,p in zip(i,k)],np.int64)
    y=(y+q//2)//q
    if u==32:
        assert np.array_equal(y,bounds.normalize(x,g))
    return y


def exact(a,b):
    assert int(abs(a).max())*int(abs(b).max())*a.shape[1]<2**53
    return (a.astype(float)@b.astype(float).T).astype(np.int64)


def heads(l,u,y,r):
    g=gg[l,int(r=="k")]
    a,b=np.hstack((co*g[0],co*g[1])),np.hstack((-si*g[1],si*g[0]))
    out=[]
    for j,w in enumerate(get(l,f"self_attn.{r}_proj").reshape(-1,128,n)):
        p=schedule[l,r,j]
        z=exact(y,codes(w,4096))
        assert ((z.astype(float)**2).sum(1)<2**62).all()
        d=(z*z).sum(1)+4295*512*u*u
        top=(u*int(p["ideal"])+int(p["error"]))**2+4295*512*u*u
        assert int(d.max())<=top<=int(p["cap"])
        ix=np.searchsorted(high,d.astype("u8"))
        k,q0=keys[ix],denoms[ix]
        assert ((low[ix]<=d)&(d<=high[ix])).all()
        nu=int(p["nu"])
        assert max(k)<=nu<=10
        t=1<<nu
        v=(1<<(nu-k))[:,None]*(((a+t//2)//t)*z+((b+t//2)//t)*z[:,np.arange(128)^64])
        assert (abs(v)<=3334*q0[:,None]).all()
        out.append(((v+q0[:,None]//2)//q0[:,None]).astype(float))
    return out


def scores(l,u,y):
    queries,keys0=(heads(l,u,y,r) for r in "qk")
    probs=np.empty((16,n,n))
    data={b:np.zeros((16,n,n),np.int32) for b in tabs if b!=17 or u==16}
    for h,w in enumerate(queries):
        sc=w@keys0[h//2].T
        v=np.where(live,sc,-np.inf)
        p=np.exp((v-v.max(1,keepdims=True))/tau)
        probs[h]=p/p.sum(1,keepdims=True)
        for b,m in data.items():
            peak=ml.put(n,b,ct.c_void_p(sc.ctypes.data),ct.c_void_p(tabs[b].ctypes.data),
                         ct.c_void_p(m[h].ctypes.data))
            tv=abs(m[h]/(1<<b)-probs[h]).sum(1)/2
            weights.append(dict(layer=l,head=h,b=b,peak=peak,tv=tv.sum(),worst=tv.max()))
    return probs,data


def att(probs,v):
    return np.concatenate([m.astype(float,copy=False)@v[:,h//2]
                           for h,m in enumerate(probs)],axis=1)


def multiply(m,b,v,o,d):
    assert int(abs(v).max())*(1<<b)<2**53
    y=att(m,v.astype(float)).astype(np.int64)
    h=(y+2**23)>>24
    l=y-(h<<24)
    a,c=exact(h,o),exact(l,o)
    assert int(abs(a).max())*2**24+int(abs(c).max())<2**63-2**40
    z=(a<<24)+c
    assert (z%d==0).all()
    return z//d


def screen(l,x):
    u=32 if l<23 else 16
    b0=16 if u==32 else 17
    g=codes(get(l,"input_layernorm"),1024)
    y=rms(x,g,u)
    p,grid=scores(l,u,y)
    V=get(l,"self_attn.v_proj")
    O=get(l,"self_attn.o_proj")
    vr=(y.astype(float)@V.T).reshape(n,8,128)*(32/u)
    ref=att(p,vr)@O.T
    ideal={b:att(m,vr)@O.T/(1<<b) for b,m in grid.items()}
    previous=None
    for label,b,scale,d,wv,m in [
         ("split",20,32,1,4096,-1),("prime",20,32,1,1,16),("prime4",20,32,1,1,4),
         ("full",b0,40,1,4096,0),("mass18",18,40,1,2048,0),("mass20",20,40,1,1024,0),
         ("short12",12,32,1,1024,0),("short14",14,32,1,512,0),("short16",16,32,1,256,0),
         ("dual2",14,32,2,724,0),("dual4",14,32,4,1024,0)]:
        D=J if m>0 else 1<<scale
        if m:
            v=codes(V,q*32,m*u) if m>0 else codes(V,4096)
            o=codes(O,4096)
            vs=q*32/(m*u) if m>0 else 4096
            os=4096
        else:
            vs=wv
            os=(D>>b)*d*32/(u*wv)
            if d>1:
                v=np.vstack([lattice(a*wv,2*d) for a in V.reshape(8,128,n)])
                o=np.hstack([lattice(a.T*os,2*d).T for a in O.reshape(n,16,128).transpose(1,0,2)])
            else:
                v,o=codes(V,wv),codes(O,int(os))
                assert int(os)==os
        bank=v.reshape(8,128,n)
        rows=o.reshape(n,16,128)
        if m==-1:
            xcap=contract(cl,g,u,bank,rows)<<b
            l1=max(map(int,abs(o).sum(1)))
            cap=(xcap+128*u-1)//(128*u)+(l1<<b)//2
        else:
            cap=contract(cl,g,u,bank,rows,d,m)<<b
        lim=price(cap,D)
        assert lim["margin"]>0
        raw=exact(y,v).reshape(n,8,128)
        if m>0:
            raw=(raw*m+q//2)//q
        if m==-1:
            raw=(raw+64*u)//(128*u)
        N=multiply(grid[b],b,raw,o,d)
        assert int(abs(N).max())<=cap
        z=(N+D//2)//D
        if previous is None:
            previous=z
        t=N+D//2-D*z
        assert t.min()>=0 and t.max()<D
        pair=dict(n=0,edge=0,both=0,one=0,switches=0)
        if scale==40:
            pair=encode(t[:,::2].ravel(),t[:,1::2].ravel(),D,16777215)
        cost.append(dict(layer=l,arm=label,u=u,mass=b,wv=vs,wo=os,d=d,
                         v_sse=float(((v/vs-V)**2).sum()),o_sse=float(((o/os-O)**2).sum()),
                         peak=int(abs(N).max()),**lim,**pair))
        e=z-ref
        ev=z-ideal[b]
        em=ideal[b]-ref
        delta=z-previous
        quality.append(dict(layer=l,arm=label,items=z.size,sse=float((e**2).sum()),
                  magnitude=float((ref**2).sum()),value=float((ev**2).sum()),mass=float((em**2).sum()),
                  peak=float(abs(e).max()),output=int(abs(z).max()),different=np.count_nonzero(delta),
                  split=int((delta*delta).sum())))
    print(l,int(abs(previous).max()),max(r["peak"] for r in weights if r["layer"]==l),flush=True)


states=bounds.states(root/"p1001","p1001")
for l,x in enumerate(states):
    screen(l,x)
assert l==27
save("weights",weights)
save("registration",cost)
save("quality",quality)
summary=[]
for label in dict.fromkeys(r["arm"] for r in quality):
    a=[r for r in cost if r["arm"]==label]
    v=[r for r in quality if r["arm"]==label]
    total=sum(r["items"] for r in v)
    res=dict(arm=label,items=total,margin=min(r["margin"] for r in a),
             cap=max(r["update"] for r in a),edge=sum(r["edge"] for r in a),
             pairs=sum(r["n"] for r in a),peak=max(r["peak"] for r in v),
             different=sum(r["different"] for r in v))
    for col in ("sse","value","mass","magnitude","split"):
        res[col]=math.sqrt(sum(r[col] for r in v)/total)
    summary.append(res)
    print(label,res["edge"],*[round(res[k],5) for k in ("sse","value","mass","split")],res["peak"],flush=True)
save("summary",summary)

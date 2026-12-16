"""I0476. Scores on identical input histories. Run cells.py first."""
from pathlib import Path
import ctypes as ct
import csv
import hashlib
import math
import sys
import numpy as np
import cells

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"raw-head"))
import bounds

root, raw, lib = map(Path,sys.argv[1:])
dll = ct.CDLL(str(lib.resolve()))
i, u, a, b = ct.c_int64, ct.c_uint64, np.ctypeslib.ndpointer(dtype="<i8",flags="C"), np.ctypeslib.ndpointer(dtype="<f8",flags="C")
dll.heads.argtypes = [i,a,a,a,a,i,i,np.ctypeslib.ndpointer(dtype="<u8",flags="C"),a,a,i,u,a,b,a]
dll.rows.argtypes = [i,a,b,b,b]
dll.heads.restype = dll.rows.restype = None
directory = cells.data/"head-cells"
plans = {(int(p["layer"]),p["role"],int(p["head"])):p for p in cells.schedule()}
allcells = list(cells.cells(list(cells.good())))
hi = np.array([p["hi"] for p in allcells],"<u8")
key,prime = (np.array([p[k] for p in allcells],"<i8") for k in ["k","q"])
modes = ["shaped12","shaped","nearest","dense","fixed","two","dynamic"]
get = bounds.model(raw)
rawg = np.array([[get(l,f"self_attn.{r}_norm") for r in "qk"] for l in range(28)]).reshape(28,2,2,64)
ratio = np.sqrt(np.linalg.norm(rawg[:,1],axis=1)/np.linalg.norm(rawg[:,0],axis=1))
gg = rawg*(256*26/16)*np.stack([ratio,1/ratio],axis=1)[:,:,None,:]
codes = np.floor(gg+.5).astype("<i2")
assert hashlib.sha256(codes).hexdigest() == "607a8246d947f2831903f909257eec210fdf301502101012ebe4e901283262b9"
tau = 64*np.sqrt(128)*(26/16)**2
ex = np.floor(np.exp(-np.arange(131072)/tau)*(1<<20)+.5).astype("<i4")
assert hashlib.sha256(ex).hexdigest() == "06cf5d742eeced84c544adc7de9af9fc9edefeefb221c74fa3855df5ff94ec94"
ex = ex.astype("<i8")
n = 1024
theta = np.arange(n)[:,None]*1e6**(-np.arange(0,128,2)/128)
co,si = np.cos(theta),np.sin(theta)
assert int(abs(codes).max())*256+512 <= 1200000
c,s = (np.floor(z*256+.5).astype("<i8") for z in [co,si])
assert (c*c+s*s).max()<=257**2
keep = np.tri(n,dtype=bool)
total = n*(n+1)//2
coord, addresses, pairs = [],[],[]
hist = np.zeros(len(hi),np.int64)


def rotate(v,a,b,scale):
    d = 128*np.sqrt(32*(v*v).sum(1)+4295*scale**2)
    return (a*v+b*v[:,np.arange(128)^64])/d[:,None]


def role(l,r,y):
    g = codes[l,int(r=="k")].astype(np.int64)
    a = np.concatenate([c*g[0],c*g[1]],axis=1)
    b = np.concatenate([-s*g[1],s*g[0]],axis=1)
    g0 = gg[l,int(r=="k")]
    aa = np.concatenate([co*g0[0],co*g0[1]],axis=1)*256
    bb = np.concatenate([-si*g0[1],si*g0[0]],axis=1)*256
    w = get(l,f"self_attn.{r}_proj").reshape(-1,128,1024)
    heads = []
    yf = y.astype(float)
    for j,v in enumerate(w):
        p = plans[l,r,j]
        bits,nu = int(p["bits"]),int(p["nu"])
        def project(m):
            t = np.floor(v*(1<<m)+.5)
            assert np.max(abs(yf))*np.max(abs(t))*1024 < 2**53
            return (yf@t.T).astype("<i8",order="C")
        z12 = project(12)
        z = z12 if bits==12 else project(bits)
        v0 = yf@v.T
        ref = rotate(v0,a,b,1.)
        exact = rotate(v0,aa,bb,1.)
        out = np.empty((len(modes),n,128),"<i8")
        target = np.empty_like(ref,order="C")
        meta = np.empty((n,6),"<i8")
        dll.heads(n,z12,z,a,b,bits,nu,hi,key,prime,len(hi),int(p["energy_cap"]),out,target,meta)
        assert np.max(abs(target-rotate(z.astype(float),a,b,1<<bits)))<1e-8
        assert np.max(abs(target-out[2]))<=.50000001
        assert np.max(abs(target-out[3]))<1.208
        # Direct integer checks on one full row of every head.
        at = (331*j+279*l+int(r=="k")*409) % n
        xr = z[at].tolist()
        D = 32*sum(d*d for d in xr)+4295*4**bits
        lab = allcells[int(meta[at,0])]
        qp, ep = lab["q"],lab["k"]
        assert 32*lab["lo"] <= D <= 32*lab["hi"]
        def root_code(v):
            d = math.isqrt(4*v*v//(D*128**2))
            return (1 if v>=0 else -1)*((d+1)//2)
        for ix in range(128):
            u0,v0 = int(a[at,ix]),int(b[at,ix])
            xp,xt = xr[ix],xr[ix^64]
            rr = [root_code(u0*xp+v0*xt),
                  (root_code(cells.L*u0)*xp+root_code(cells.L*v0)*xt+cells.L//2)//cells.L]
            for shift in meta[at,2:5].tolist():
                z0 = 1<<shift
                h = (u0+z0//2)//z0*xp+(v0+z0//2)//z0*xt
                rr.append(((h<<(shift-ep))+qp//2)//qp)
            assert rr==out[2:,at,ix].tolist()
        np.add.at(hist,meta[:,0],1)
        addresses.append(dict(layer=l,role=r,head=j,bits=bits,nu=nu,emin=int(meta[:,1].min()),
                              emax=int(meta[:,1].max()),used=len(np.unique(meta[:,0])),
                              fine=int(np.count_nonzero(meta[:,3]!=nu)),max_product=int(meta[:,5].max()),
                              **{f"exp_{k}":int(np.count_nonzero(meta[:,1]==k)) for k in range(-8,11)}))
        for mode,val in zip(modes+["gain_phase","weight"],[*out,ref,target]):
            delta = val-ref
            if mode=="gain_phase":
                delta = ref-exact
            de = val-target
            coord.append(dict(layer=l,role=r,head=j,mode=mode,n=val.size,
                sse=float((delta*delta).sum()),peak=float(abs(delta).max()),
                local_sse=float((de*de).sum()),local_peak=float(abs(de).max()),
                changed=int(np.count_nonzero(val!=out[2])),max_value=float(abs(val).max())))
        heads.append((np.ascontiguousarray(ref),out.astype(float)))
    return heads


def measure(l,j,q,k):
    ideal = q[0]@k[0].T
    shifted = np.where(keep,ideal,-np.inf)
    top = shifted.max(1,keepdims=True)
    prob = np.exp((shifted-top)/tau)
    prob /= prob.sum(1,keepdims=True)
    prob = np.ascontiguousarray(prob)
    for mode,x,z in zip(modes,q[1],k[1]):
        result = np.ascontiguousarray(x@z.T)
        stats = np.zeros(5,float)
        dll.rows(n,ex,result,prob,stats)
        err = (result-ideal)/tau
        err = np.where(keep,err,0)
        pairs.append(dict(layer=l,head=j,mode=mode,rows=n,pairs=total,
                          max_error=float(abs(err).max()),sse=float((err*err).sum()),
                          tv=stats[0],worst=stats[1],prob_sse=stats[2],
                          max_gap=int(stats[3]),bad=int(stats[4])))


for l,x in enumerate(bounds.states(root/"p1001","p1001")):
    assert len(x)==n
    g = np.floor(get(l,"input_layernorm")*1024+.5).astype(np.int64)
    y = bounds.normalize(x,g)
    qh = role(l,"q",y)
    kh = role(l,"k",y)
    for j,h in enumerate(qh):
        measure(l,j,h,kh[j//2])
    print(l,max(p["max_gap"] for p in pairs),flush=True)
cells.save("coordinates",coord)
cells.save("use",addresses)
cells.save("scores",pairs)
assert hist.sum()==n*672
summary = []
for mode in modes+["gain_phase","weight"]:
    c1 = [v for v in coord if v["mode"] == mode]
    c2 = [v for v in pairs if v["mode"] == mode]
    sites = sum(v["n"] for v in c1)
    v = dict(mode=mode,sites=sites,rms=np.sqrt(sum(w["sse"] for w in c1)/sites),
             peak=max(w["peak"] for w in c1),local_rms="",local_peak="",changed="",max_code="",
             pairs="",score_rms="",score_peak="",tv="",worst="",max_gap="",bad="")
    if c2:
        count = sum(w["pairs"] for w in c2)
        v.update(local_rms=np.sqrt(sum(w["local_sse"] for w in c1)/sites),
                 local_peak=max(w["local_peak"] for w in c1),changed=sum(w["changed"] for w in c1),
                 max_code=int(max(w["max_value"] for w in c1)),pairs=count,
                 score_rms=np.sqrt(sum(w["sse"] for w in c2)/count),score_peak=max(w["max_error"] for w in c2),
                 tv=sum(w["tv"] for w in c2)/(n*448),worst=max(w["worst"] for w in c2),
                 max_gap=max(w["max_gap"] for w in c2),bad=sum(w["bad"] for w in c2))
    summary.append(v)
    print(v,flush=True)
cells.save("summary",summary)
print("cells",int(np.count_nonzero(hist)), "head rows",int(hist.sum()),flush=True)

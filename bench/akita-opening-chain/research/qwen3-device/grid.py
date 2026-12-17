"""Screen projection tails from private integer infer reports. Export only counts."""
import csv, hashlib, json, math, sys
from pathlib import Path
import numpy as np

if not __debug__: raise RuntimeError('enable assertions')
root, model, reg, dest = map(Path,sys.argv[1:])
K = 1024
N = 151936
grid = 8192
w = np.memmap(model/'tiles.bin','<i2','r',shape=(N,K)).astype(np.float32)
gain = np.fromfile(model/'constants.bin','<i2',K).astype(np.int64)
rad = np.fromfile(reg,'<u2',N,offset=79+712616).astype(np.int32)
assert rad.max() <= 2048
rows = []
def ceil_norm(x,d):
    return 1+math.isqrt(int(x)-1)//int(d) if x else 0

for name in ('shape33','shape1024','sample','p1001'):
    data = json.loads((root/(name+'.infer')).read_text())
    k = 1 if name=='p1001' else 20
    raw = np.asarray(data['final_h'],dtype=np.int64).reshape(-1,K)*gain
    leaders = np.asarray(data['leaders'])
    tip = (leaders[:,k-1,1]<<20)-(1<<19)-1
    n = len(tip)
    lower = np.array([max(1,ceil_norm(v,1008*grid)) for v in (raw*raw).sum(1)])
    # The registered radii and row norms keep all products exact in binary64.
    wf = w.astype(np.float64)
    hist = {v:np.zeros((n,256),np.int32) for v in (0,8,10)}
    for start in range(0,n,96):
        sl = slice(start,start+96)
        gap = tip[sl,None]-(raw[sl].astype(np.float64)@wf.T).astype(np.int64)
        for v,h in hist.items():
            buck = np.clip(gap//(grid*(65536+v*rad)),0,255).astype(np.int32)
            for row,x in enumerate(buck):
                h[start+row] = np.bincount(x,minlength=256)
    del wf
    configs = [('fixed',0,np.full(n,s,np.int64)) for s in (786432,262144,196608)]
    for count,v in [(256,0),(256,8),(256,10),(64,10),(512,10),(1024,10)]:
        tail = hist[v][:,::-1].cumsum(axis=1)[:,::-1]
        configs.append((count,v,grid*np.maximum(lower,(tail>count).sum(1))))
    for count,v,s in configs:
        assert s.max()<=2**21 and s.min()>=grid
        q = (raw+s[:,None]//2)//s[:,None]
        d = raw-q*s[:,None]
        e = np.array([ceil_norm(wi,si) for wi,si in zip((d*d).sum(1),s)],dtype=np.int32)
        nq = int((q*q).sum(1).max())
        assert e.max()<=16 and nq<8192**2
        # The sum of absolute products is bounded by 8192*2048=2^24.
        edges = pos = neg = peak = 0
        for start in range(0,n,96):
            sl = slice(start,start+96)
            z = (tip[sl]//s[sl])[:,None]-e[sl,None]*rad-(q[sl].astype(np.float32)@w.T).astype(np.int32)
            assert z.min() >= -(1<<23) and z.max() < 1<<23
            cost = (z<0).sum(1)+k-(np.take_along_axis(z,leaders[sl,:k,0],axis=1)<0).sum(1)
            peak = max(peak,int(cost.max()))
            edges += int(cost.sum())
            pos += int((z>=65536).sum())
            neg += int((z<0).sum())
        codes = (s//grid-1).astype('u1').tobytes()
        rows.append(dict(case=name,tail=count,radius=v,step_min=s.min(),step_max=s.max(),
                         step_sha256=hashlib.sha256(codes).hexdigest(),max_norm2=nq,positive=pos,
                         negative=neg,exact=edges,peak=peak,edit_B=5*(pos+neg)+8*(edges-k*n)))
    print(name,flush=True)
with dest.open('w') as f:
    out=csv.DictWriter(f,rows[0],lineterminator='\n')
    out.writeheader()
    out.writerows(rows)

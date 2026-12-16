"""I0478. Integer upper bounds by shortened Gram iteration."""
import numpy as np
from pathlib import Path
import sys, math, csv

base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/"research/norm-lattice"))
from plan import lattice, bounds, P, eps, key_shift
out=base/"results/gram-cap"


def save(name,rows):
    with (out/(name+".csv")).open("w") as f:
        w=csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def gram(w):
    assert w.shape==(128,1024) and abs(w).max()<2**31
    a,b=(w>>16).astype(float),(w%65536).astype(float)
    z=b@a.T
    c=((a@a.T).astype(np.int64)<<16)+(z+z.T).astype(np.int64)
    if abs(c).max()>=2**39:
        c=c.astype(object)
    return (c<<16)+(b@b.T).astype(np.int64)


def shorten(v):
    k=max(0,int(abs(v).max()).bit_length()-22)
    s=1<<k
    x=((v+s//2)>>k).astype(np.int64)
    assert abs(x).max()<=2**22
    assert abs(v-s*x).max()<=s//2
    return s,x.astype(float)


def caps(w,depth):
    g=gram(w)
    scales,upper=[],[]
    for j in range(depth+1):
        r=int(abs(g).sum(1).max())
        for step in reversed(scales):
            r=step*bounds.ceilroot(r)+128*(step//2)
        upper.append(min(r,upper[-1]) if upper else r)
        if j<depth:
            s,x=shorten(g)
            scales.append(s)
            g=(x@x.T).astype(np.int64)
            assert abs(g).max()<=2**51
    return upper


def radii(w,g,depth=8):
    a,b=caps(w*g,depth),caps(w,depth)
    return [(32*bounds.ceilroot(u)+64*bounds.ceilroot(v))**2+eps for u,v in zip(a,b)]


def scan(get):
    old={(int(r["layer"]),r["role"],int(r["head"])):int(r["gram"])+eps
         for r in csv.DictReader((base/"results/raw-head/bounds.csv").open()) if r["bits"]=="12"}
    per,plans=[],[]
    for i in range(28):
        g=np.floor(get(i,"input_layernorm")*1024+.5).astype(np.int64)
        for role in "qk":
            for h,x in enumerate(get(i,f"self_attn.{role}_proj").reshape(-1,128,1024)*4096):
                w=lattice(x,1)
                z=radii(w,g)
                assert z[0]==old[i,role,h]
                # Only for comparing tightness with an approximate spectrum.
                vf=(w*g).astype(float)
                diagnostic=1024*np.linalg.eigvalsh(vf@vf.T)[-1]+eps
                for j,r in enumerate(z):
                    per.append(dict(layer=i,role=role,head=h,depth=j,cap=r,nu=key_shift(r),
                                    diagnostic=float(diagnostic),ratio=r/diagnostic))
                for d in (1,2,4,8,16):
                    t=w if d==1 else lattice(x,d)
                    r=z[-1] if d==1 else radii(t,g)[-1]
                    if r<d*P:
                        break
                assert r<d*P
                plans.append(dict(layer=i,role=role,head=h,D=d,cap=z[-1],lattice_cap=r,
                                  nu=key_shift(z[-1]),lattice_nu=key_shift(r),
                                  changed=int((w!=t).sum()),
                                  ties=int((((w-x)**2==(t-x)**2)&(w!=t)).sum()),
                                  sse=float(((t-x)**2).sum()),original=float(((w-x)**2).sum())))
        print(i,len(plans),flush=True)
    save("iteration",per)
    save("schedule",plans)
    stats=[]
    for depth in range(9):
        v=[r for r in per if r["depth"]==depth]
        stats.append(dict(depth=depth,peak=max(r["cap"] for r in v),
                     peak_nu=max(r["nu"] for r in v),
                     fail1=sum(r["cap"]>=P for r in v),fail2=sum(r["cap"]>=2*P for r in v),
                     fail4=sum(r["cap"]>=4*P for r in v),fail8=sum(r["cap"]>=8*P for r in v),
                     median_ratio=float(np.median([r["ratio"] for r in v])),
                     max_ratio=max(r["ratio"] for r in v)))
    save("summary",stats)
    from collections import Counter
    print(Counter(r["D"] for r in plans))
    for k in ("changed","ties","sse","original"):
        print(k,sum(r[k] for r in plans))


if __name__=="__main__":
    scan(bounds.model(Path(sys.argv[1])))

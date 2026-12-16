"""I0480. Ordinary coverage, exact corrections and row-dependent plans."""
from pathlib import Path
from itertools import product
import csv, math, sys
import numpy as np

out=Path(__file__).resolve().parents[2]/"results/guarded-pair"


def save(name,rows):
    with (out/(name+".csv")).open("w") as f:
        w=csv.DictWriter(f,rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def collisions(b):
    B=b*b
    U=(1-B,b-B,b-1,1,0)
    V=(B-b,1-b,1-B,0,1)
    T=tuple(x+y for x,y in zip(U,V))
    def shift(*offsets):
        return math.prod(B-(max(0,*r)-min(0,*r)) for r in zip(*offsets))
    pairs=shift(U)+shift(V)+shift(T)
    triple=shift(U,T)+shift(V,T)
    holes=pairs-triple
    n=B**5
    return dict(b=b,B=B,total=n,pairs=pairs,holes=holes,single=n-2*pairs+3*triple,
                double=pairs-3*triple,triple=triple,rate=holes/n)


def encode(x,y,D,C,b=256):
    """Find any ordinary code or reconstruct both exact edge digits."""
    B=b*b
    t=D-B*b-(B-1)*C
    assert B-b<=t<=B*b and 0<C<=B*b
    assert x.shape==y.shape and x.min()>=0 and x.max()<D and y.min()>=0 and y.max()<D
    H=x//C
    K=y//C
    a,c,m,h,k=np.zeros((5,x.size),np.int64)
    count=np.zeros(x.shape,np.int8)
    n=1+(B-1)*(1+b)//C
    for i,j in product(range(n),repeat=2):
        ids=np.flatnonzero(count==0)
        if ids.size==0:
            break
        u,v=H[ids]-i,K[ids]-j
        s=x[ids]-C*u
        r=y[ids]-C*v
        lo=np.maximum(0,np.maximum((s-B)//b+1,r-b*(B-1)))
        hi=np.minimum(B-1,np.minimum(s//b,r))
        mid=hi-(hi-r)%b
        ok=(u>=0)&(v>=0)&(u<B)&(v<B)&(lo<=mid)
        z=ids[ok]
        h[z],k[z],m[z]=u[ok],v[ok],mid[ok]
        a[z],c[z]=s[ok]-b*m[z],(r[ok]-m[z])//b
        count[z]=1+int(i>0)+int(j>0)
    e=np.flatnonzero(count==0)
    h[e],k[e]=np.minimum(H[e],B-1),np.minimum(K[e],B-1)
    s=x[e]-h[e]*C
    r=y[e]-k[e]*C
    f=(s>=B*b)*t
    g=(r>=B*b)*t
    p,a[e]=np.divmod(s-f,B)
    c[e],q=np.divmod(r-g,b)
    assert not m[e].any() and ((0<=p)&(p<b)&(0<=q)&(q<b)).all()
    assert all(w.min()>=0 and w.max()<B for w in (a,m,c,h,k))
    x0=a+b*m+C*h
    x1=m+b*c+C*k
    x0[e]+=p*B+f
    x1[e]+=q+g
    assert (x0==x).all() and (x1==y).all()
    return dict(n=x.size,edge=e.size,both=int((count==3).sum()),
                one=int((count==2).sum()),
                switches=int((f>0).sum()+(g>0).sum()))


if __name__=="__main__":
    rows=[collisions(b) for b in (2,3,4,16,256)]
    for r in rows[:2]:
        b,B=r["b"],r["B"]
        D=B*B*b
        C=B*b-1
        a,m,c,h,k=np.indices((B,)*5).reshape(5,-1)
        occ=np.bincount((a+b*m+C*h)*D+m+b*c+C*k,minlength=D**2)
        assert np.bincount(occ).tolist()==[r[n] for n in ("holes","single","double","triple")]
        x,y=np.indices((D,D)).reshape(2,-1)
        assert encode(x,y,D,C,b)["edge"]==r["holes"]
    save("collisions",rows)
    print(rows[-1],flush=True)
    rng=np.random.default_rng(65536256)
    rows=[]
    for s in range(256,513):
        D=s<<31
        x,y=rng.integers(D,size=(2,65536))
        for label,C in [("affine",D//65536-129),("floor",(D-1)//65535-257)]:
            data=encode(x,y,D,C)
            rows.append(dict(mantissa=s,mode=label,divisor=D,stride=C,**data))
            axis=np.array([0,1,C-1,C,C+1,D//2,D-C,D-2,D-1],np.int64)
            encode(np.repeat(axis,len(axis)),np.tile(axis,len(axis)),D,C)
    save("mantissa",rows)
    for lab in ["affine","floor"]:
        v=[r for r in rows if r["mode"]==lab]
        print(lab,*[sum(r[k] for r in v) for k in ("n","edge","one","both","switches")],
              max(r["edge"] for r in v),v[-1]["edge"],flush=True)

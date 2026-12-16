"""I0477. Registration-only plans for head norms larger than the field."""
from pathlib import Path
import csv, math, sys
import numpy as np

base = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(base/"research"/n) for n in ("raw-head","head-cells")]
import bounds, cells
from cells import P, L

out = base/"results/norm-lattice"
eps = 4295*4096**2//32
codes = np.array([[(a & i).bit_count()%2 ^ b for i in range(8)] for a in range(8) for b in (0,1)])
assert np.max((codes@codes.T)%2)==0 and np.max(codes.sum(1)%4)==0


def save(name, rows):
    with (out/(name+".csv")).open("w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def upper(k,s,l=0):
    power = 2*k-21-l
    return (s*s << max(0,power)) >> max(0,-power)


def table(kind,l,top,start):
    grid = list(cells.good())
    lo = start
    for k in range(-8,13):
        for j,(q,r,c) in enumerate(grid):
            hi = min(top,upper(k,q+(grid[j+1][0] if j+1<len(grid) else q),l))
            if hi<lo:
                continue
            assert lo>upper(k,L,l) and hi<=upper(k,2*L,l)
            assert (720 << max(0,-k))**2 * hi * (1<<l) <= (q << max(k,0))**2
            yield (k,q,lo,hi)
            lo=hi+1
    assert lo==top+1


def coset(x,r,b):
    """Nearest point to x congruent to b mod r, sum congruent to 0 mod 2r."""
    y=r*np.floor((x-b)/r+.5).astype(np.int64)+b
    error=x-y
    at=np.argmax(abs(error),1)
    i,j=np.indices(at.shape)
    fix=(y.sum(1)%(2*r))!=0
    y[i,at,j]+=np.where(error[i,at,j]<0,-r,r)*fix
    return y


def lattice(x,d):
    if d==1:
        return np.floor(x+.5).astype(np.int64)
    if d==2:
        return coset(x[None],1,0)[0]
    if d==16:
        return 2*lattice(x/2,4)
    a=x.reshape(16,8,1024)
    if d==8:
        e,f=coset(a,2,0),coset(a,2,1)
        t=((f-a)**2).sum(1)<((e-a)**2).sum(1)
        y=np.where(t[:,None,:],f,e)
        assert not (y.sum(1)%4).any() and not ((y-y[:,:1])%2).any()
    else:
        assert d==4
        e=2*np.floor(a/2+.5).astype(np.int64)
        f=2*np.floor((a-1)/2+.5).astype(np.int64)+1
        loss=np.einsum("ij,cjk->cik",codes,(f-a)**2-(e-a)**2)
        mask=codes[loss.argmin(1)].transpose(0,2,1)
        y=np.where(mask,f,e)
    assert not ((y*y).sum(1)%d).any()
    return y.reshape(x.shape)


def radius(w,g):
    return 32*bounds.ceilroot(bounds.norm2(w*g))+64*bounds.ceilroot(bounds.norm2(w))


def key_shift(top):
    return next(x for x in range(13) if top<=upper(x,2*L))


def plan(get):
    original=list(csv.DictReader((base/"results/raw-head/bounds.csv").open()))
    caps={(int(p["layer"]),p["role"],int(p["head"])):int(p["gram"])+eps
          for p in original if p["bits"]=="12"}
    ranges, directories=[],[]
    for kind,l,top,start in [("full",0,max(caps.values()),eps),("even",0,P-1,eps//16),
                             ("odd",1,P-1,eps//8)]:
        rows=list(table(kind,l,top,start))
        if kind=="full":
            ranges=rows
        for k in sorted({r[0] for r in rows}):
            take=[r for r in rows if r[0]==k]
            w=max(r[3]-r[2]+1 for r in take)
            directories.append(dict(mode=kind,k=k,count=len(take),first=take[0][2],
                                    last=take[-1][3],width=w,bits=(w-1).bit_length()))
    save("tables",directories)
    worst={k:max(r[3]-r[2]+1 for r in ranges if r[0]<=k) for k in range(13)}
    for p in cells.schedule():
        l,r,h,bits=p["layer"],p["role"],p["head"],p["bits"]
        original_cap=caps[l,r,h]
        if bits==12:
            assert original_cap < P
            continue
        g=np.floor(1024*get(l,"input_layernorm")+.5).astype(np.int64)
        target=get(l,f"self_attn.{r}_proj")[128*h:128*h+128]*4096
        w=lattice(target,1)
        a=1<<(12-bits)
        v=lattice(target/a,1)
        e=w-a*v
        assert abs(e).max()<=a//2
        rf=radius(w,g)
        assert rf*rf+eps==original_cap and original_cap < a*a*P
        assert radius(v,g)**2 + eps//(a*a)==p["r_cap"]<P
        # C = <EY,(2W-E)Y>. Also try using the triangle inequality.
        re=radius(e,g)
        rc=re*min(radius(2*w-e,g),2*rf+re)
        k0=key_shift(original_cap)
        gap=worst[k0]
        D=a*a
        span=rc+gap+D-1
        kb=(span//D).bit_length()+1
        margin=P-D*(1<<(kb-1))-span
        for d in [2,4,8,16]:
            w1=lattice(target,d)
            ct=radius(w1,g)**2+eps
            if ct<d*P:
                break
        assert ct<d*P and not ((w1*w1).sum(0)%d).any()
        if d==2:
            assert not (w1.sum(0)%2).any()
        output=dict(layer=l,role=r,head=h,bits=bits,a=a,cap=original_cap,nu=k0,D=d,
                    lattice_cap=ct,lattice_nu=key_shift(ct),correction_cap=rc,step=gap,
                    signed_bits=kb,margin=margin,levels=int(abs(e).max()),nonzero=int((e!=0).sum()),
                    changed=int((w!=w1).sum()),ties=int((((w-target)**2==(w1-target)**2)&(w!=w1)).sum()))
        for name,x in zip(("full","mixed","lattice"),(w,a*v,w1)):
            output[name+"_sse"]=float(((x-target)**2).sum())
            output[name+"_weighted"]=float((((x-target)*g)**2).sum())
        yield output


if __name__=="__main__":
    from collections import Counter
    data=list(plan(bounds.model(Path(sys.argv[1]))))
    save("plan",data)
    print(len(data),Counter(v["D"] for v in data),Counter(v["signed_bits"] for v in data))
    print("margin",min(v["margin"] for v in data),"fail",sum(v["margin"]<=0 for v in data),
          "peak",max(v["correction_cap"] for v in data),"top",max(v["cap"] for v in data))
    for k in ("nonzero","changed","ties","full_sse","mixed_sse","lattice_sse",
              "full_weighted","mixed_weighted","lattice_weighted"):
        print(k,sum(v[k] for v in data))

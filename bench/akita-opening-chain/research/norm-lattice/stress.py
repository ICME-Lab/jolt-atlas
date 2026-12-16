"""I0477. True high energies and every congruent label at a fixed field residue."""
import csv, sys, bisect
import numpy as np
from pathlib import Path
from plan import P, L, out, eps, bounds, lattice, upper, table, save

get = bounds.model(Path(sys.argv[1]))
plans=list(csv.DictReader((out/"plan.csv").open()))
full=list(table("full",0,max(int(p["cap"]) for p in plans),eps))
classes=[]
for k,q,l,h in full:
    for left,right in [(0,P-1),(P,4*P-1),(4*P,16*P-1)]:
        x,y=max(left,l),min(right,h)
        if x<=y:
            classes.append((k,q,x,y))
assert len(classes)==len(full)+2 and all(a[3]+1==b[2] for a,b in zip(classes,classes[1:]))
limit=[x[3] for x in classes]
off=[list(table("even",0,P-1,eps//16)),list(table("odd",1,P-1,eps//8))]
ceilings=[[v[3] for v in rows] for rows in off]


def energy(x):
    return sum(int(a)**2 for a in x)


records=[]
for p in plans:
    l,h,r=int(p["layer"]),int(p["head"]),p["role"]
    a,d,nu=int(p["a"]),int(p["D"]),int(p["nu"])
    g=np.floor(1024*get(l,"input_layernorm")+.5).astype(np.int64)
    raw=get(l,f"self_attn.{r}_proj")[128*h:128*h+128]*4096
    w=lattice(raw,1)
    v=lattice(raw/a,1)
    e=w-a*v
    w1=lattice(raw,d)
    gram=(w*g).astype(float)
    top=np.linalg.eigh(gram@gram.T)[1][:,-1]
    z=gram.T@top
    z*=np.sign(z[abs(z).argmax()])/np.linalg.norm(z)
    inp=np.floor(np.array([z,-z])*2**21+.5).astype(np.int64)
    assert abs(inp).max()<=2**21
    for sign,y in enumerate(bounds.normalize(inp,g)):
        X=w@y
        t=v@y
        r0=e@y
        assert (X==a*t+r0).all()
        R,T,C=energy(X)+eps,energy(t)+eps//(a*a),sum(int(i)*(2*int(j)-int(i)) for i,j in zip(r0,X))
        assert R==a*a*T+C and abs(C)<=int(p["correction_cap"])
        assert R<=int(p["cap"])<a*a*P and T<P
        aliases,passed,valid,nearest=0,0,0,P
        for j in range(a*a):
            rp=R%P+j*P
            if not eps<=rp<=limit[-1]:
                continue
            k,q,x,u=classes[bisect.bisect_left(limit,rp)]
            if k>nu:
                continue
            assert 0<=x<=rp<=u<a*a*P and u-x<int(p["step"])
            small=(R-x)%P
            other=(u-R)%P
            assert small+other==u-x and small<2**61 and other<2**61
            K=(T-x//(a*a)+P//2)%P-P//2
            yes=-(1<<(int(p["signed_bits"])-1))<=K<(1<<(int(p["signed_bits"])-1))
            if rp==R:
                valid+=yes
                assert a*a*K+C==x%(a*a)+small
            else:
                aliases+=1
                passed+=yes
                nearest=min(nearest,abs(K))
        assert valid==1 and passed==0
        R1=energy(w1@y)+eps
        assert R1<=int(p["lattice_cap"])<d*P and R1%d==0
        scalar=(R1*pow(d,-1,P))%P
        assert d*scalar==R1
        j=d.bit_length()-1
        t0=j%2
        kl,ql,_,_=off[t0][bisect.bisect_left(ceilings[t0],scalar)]
        kf,qf,_,_=full[bisect.bisect_left([u for _,_,_,u in full],R1)]
        assert kf==kl+j//2 and ql==qf
        records.append(dict(layer=l,role=r,head=h,sign=1-2*sign,a=a,D=d,R=R,R_lattice=R1,
                            wraps=R//P,wraps_lattice=R1//P,T=T,C=C,alternatives=aliases,
                            false_accepts=passed,min_false=nearest if aliases else ""))
save("stress",records)
from collections import Counter
print(len(records),Counter(r["wraps"] for r in records),Counter(r["wraps_lattice"] for r in records))
print(max(r["R"] for r in records),max(r["R_lattice"] for r in records),
      sum(r["alternatives"] for r in records),min(r["min_false"] for r in records if r["alternatives"]))

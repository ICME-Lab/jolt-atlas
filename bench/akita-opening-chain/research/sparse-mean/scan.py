"""I0494. Whole Q10 rows, exact integer costs, no sampling."""
import csv,math,sys
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/"research/attention"))
from measure import clipped_dot, public
inputs=Path(sys.argv[1])
out=base/"results/sparse-mean"
old={r["case"]:r for r in csv.DictReader((out.parent/"rotary-rectangle/prices.csv").open())}
older={(r["case"],int(r["layer"]),int(r["head"])):r for r in csv.DictReader((out.parent/"attention/quotient.csv").open())}
B=65536
P=2**64-59
C=2**28+2**23
def save(name,rows):
    with (out/(name+".csv")).open("w") as f:
        w=csv.DictWriter(f,rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
ranks=np.array([(math.comb(128,j)-1).bit_length() for j in range(129)])
def peak(v):return int(abs(v).max())
def select(d,H,s,e):
    a=s*d-B
    assert int(a.min())>=0 and int(a.max())<B
    Y=s*(H-e)
    assert not np.any(Y&1)
    Y//=2
    assert np.all(Y>=0) and np.all(Y<B+a)
    upper=Y>=B
    lower=Y<a
    assert not np.any(lower&upper)
    k0,k1=upper.sum(axis=1),lower.sum(axis=1)
    side=k1<k0
    pred=np.where(side[:,None],~lower,upper)
    key=Y-a*pred
    assert int(key.min())>=0 and int(key.max())<B
    k=np.minimum(k0,k1)
    assert np.array_equal((pred!=side[:,None]).sum(axis=1),k) and int(k.max())<=64
    return k0,k1,side,k,pred,key
def entropy(n):
    x=np.bincount(n)
    return -float(np.dot(x[x>0],np.log2(x[x>0]/len(n))))
def summary(d):
    return [int((d<=k).sum()) for k in (361,512,724,1024,2048,4096,8192,16384,32768)]
def check_denominators():
    d=np.arange(127,130049,dtype=np.int64)
    s=(B+d-1)//d
    e=(s&d&1)
    a=s*d-B
    assert int(s.min())==1 and int(s.max())==517
    assert int(a.min())>=0 and int(a.max())<B
    for x in (-1,0,1,2):
        H=np.where(x<=0, (d&1)+2*x, 2*d-(2-(d&1))+2*(x-1))
        Y=s*(H-e)
        assert not np.any(Y&1)
        assert np.all((((Y>=0)&(Y<2*B))|((Y>=2*a)&(Y<2*(B+a))))==(x in (0,1)))
    assert 517*(2**48+130048*(1+2*C)+1)+2*(2*B-2)<P
check_denominators()
heads=[]
bins=[]
prices=[]
for case,info in old.items():
    records=[]
    for layer,t,q,k,v,lookup,_ in public(inputs,case):
        mask=np.tri(t,dtype=bool)
        for h in range(16):
            score=clipped_dot(q[:,h],k[:,h//2].T)
            gap=np.where(mask,np.where(mask,score,-2**62).max(axis=1,keepdims=True)-score,-1)
            wt=np.where(mask,lookup[(gap>>20).clip(0,4095)],0)
            d=wt.sum(axis=1,keepdims=True)
            assert int(d.min())>=127 and int(d.max())<=130048
            n=clipped_dot(wt,v[:,h//2])
            o=(2*n+d)//(2*d)
            H=2*n+d-2*d*o
            assert peak(n)<=2**47 and peak(o)<C
            assert np.all((H>=0)&(H<2*d))
            top=max(peak(H),peak(2*d-1-H))
            if case!="p1001":
                row=older[case,layer,h]
                assert (int(gap.max()),int(d.max()),top)==tuple(int(row[a]) for a in ("max_gap","den_max","round_max"))
            s=(B+d-1)//d
            e=s&d&1
            k0,k1,side,rare,b,y=select(d,H,s,e)
            assert np.array_equal(2*y,s*(2*n+d-2*d*(o+b)-e)+2*B*b)
            assert np.all((s%2==1)|(e==0))
            # Evaluate the projected numerator and the original public correction.
            proj=(np.arange(128,dtype=np.int64)*109+57)%257-128
            mass=int(proj.sum())
            vo=clipped_dot(v[:,h//2],proj[:,None])
            left=clipped_dot(wt,vo)
            assert np.array_equal(left,n@proj[:,None])
            assert np.array_equal(2*(y@proj[:,None]),s*(2*left+(d-e)*mass-2*d*((o+b)@proj[:,None]))+2*B*(b@proj[:,None]))
            # A no-parity alternative uses an even scale and no extra bit.
            if int(d.max())<B:
                ss=2*((B+2*d-1)//(2*d))
                _,_,_,ev,_,_=select(d,H,ss,np.zeros_like(d))
            else:ev=np.full(t,-1)
            x=H//2
            power=np.left_shift(1,np.floor(np.log2(d)).astype(int))
            sd=np.minimum((x>=power).sum(axis=1),(x<d-power).sum(axis=1))
            poly=x*(d-1-x)
            assert np.all(poly>=0) and np.all((poly[d[:,0]<=512])<B)
            assert np.all((poly[d[:,0]%2==0]&1)==0)
            rec=np.column_stack([d,s,e,k0,k1,side,rare,ev,sd])
            records.append(rec)
            heads.append(dict(case=case,layer=layer,head=h,T=t,dmax=int(d.max()),amax=int((s*d-B).max()),
                stop=int((rare==0).sum()),other_side=int(side.sum()),upper=int(k0.sum()),lower=int(k1.sum()),
                exceptions=int(rare.sum()),peak=int(rare.max()),even=int(ev.sum()),dyadic=int(sd.sum()),
                ymax=int(y.max()),slack=top))
    rows=np.concatenate(records)
    d,s,e,k0,k1,flip,n,ev,dy=rows.T
    assert len(d)==t*28*16 and np.all(n==np.minimum(k0,k1))
    nr=len(d)
    live=nr*128
    simple=10*nr+int((s&1).sum())+nr+int((n+1+ranks[n]).sum())
    naive=10*nr+int((s&1).sum())+int((k0+1+ranks[k0]).sum())
    even=9*nr+nr+int((ev+1+ranks[ev]).sum()) if int(ev.min())>=0 else -1
    assert int(s.max())<=517
    if even>=0: assert int(((B+2*d-1)//(2*d)).max())<=259
    joint=2*s+e
    est=entropy(joint)+entropy(n*2+flip)+int(ranks[n].sum())
    orig=int(info["compact_with_response"])
    prices.append(dict(case=case,T=t,rows=nr,live=live,denom=int(np.unique(d).size),dmax=int(d.max()),
        amax=int((s*d-B).max()),scale_max=int(s.max()),odd=int((s%2).sum()),e=int(e.sum()),
        upper=int(k0.sum()),lower=int(k1.sum()),flip=int(flip.sum()),exceptions=int(n.sum()),rate=float(n.sum()/live),
        no_exception=int((n==0).sum()),peak=int(n.max()),even=int(ev.sum()),dyadic=int(dy.sum()),
        naive_bits=naive,simple_bits=simple,bytes=(simple+7)//8,even_bits=even,entropy_bits=round(est,3),
        original=2*live,one_per=live+nr,previous=orig,total=orig-live+nr,
        **dict(zip(("le361","le512","le724","le1024","le2048","le4096","le8192","le16384","le32768"),summary(d)))))
    for level in range(int(d.min()).bit_length()-1,int(d.max()).bit_length()):
        m=(d>=2**level)&(d<2**(level+1))
        if not np.any(m):continue
        bins.append(dict(case=case,bits=level+1,rows=int(m.sum()),distinct=int(np.unique(d[m]).size),
            exact_size=int(np.unique(d[m]).sum()),upper=int(k0[m].sum()),lower=int(k1[m].sum()),
            flip=int(flip[m].sum()),exceptions=int(n[m].sum()),none=int((n[m]==0).sum()),
            dyadic=int(dy[m].sum()),rankbits=int(ranks[n[m]].sum())))
    for name,vals in zip(["heads","bands","prices"],[heads,bins,prices]):save(name,vals)
    print(case,nr,int(n.sum()),round(n.sum()/live,6),(simple+7)//8,flush=True)

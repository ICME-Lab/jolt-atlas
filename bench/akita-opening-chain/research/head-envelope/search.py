"""I0429. Minimize t + 1023 sqrt(A/2) at the O0155 six-unit schedules."""
from collections import defaultdict
from itertools import product
from math import isqrt,sqrt
from pathlib import Path
from decimal import Decimal,localcontext
import csv,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'plain-gains'))
import certify as c

D,h=c.D,c.H
out=c.data/'head-envelope'

def ceildiv(a,b):return -(-a//b)

def candidates(N,C,T,R):
    lo=max(0,ceildiv(N,D)-T)
    hi=N//D+T
    if not lo:yield N,0,0,0
    for x in range(max(1,isqrt(lo)-R),min(isqrt(hi),C)+1):
        first=max(x,ceildiv(lo,x))
        last=min(C,x+R,hi//x,max(x,ceildiv(N,D*x)))
        for y in range(first,last+1):
            yield abs(D*x*y-N),x*x+y*y,x,y

def measure(rows):
    return max(abs(D*abs(p*q)-N) for N,p,q in rows),sum(p*p+q*q for _,p,q in rows)

def better(E,A,e,a,H):
    J=(D*H)**2
    delta=E-e
    assert delta>=0
    r=J*(a-A)-2*delta**2
    return r>0 and r*r>8*delta**2*J*A

def solve(rows,C,H):
    d=len(rows)
    e,a=measure(rows)
    s=isqrt(sum(N for N,_,_ in rows)//D)
    U=ceildiv(e,D)+isqrt(H*H*a//2)+1
    if s>H*d:
        T=ceildiv((U-H*s)*s,s-H*d)
        R=isqrt(2*U**2//H**2-2*s*s+2*d*T)
    else:T,R=C*C,C
    pool=[]
    seen=0
    for i,(N,p,q) in enumerate(rows):
        assert 0<=N<=D*C*C and 0<=abs(p)<=abs(q)<=C
        assert abs(abs(p*q)*D-N)<=D*T and abs(abs(p)-abs(q))<=R
        z=sorted(candidates(N,C,T,R))
        seen+=len(z)
        best=2*C*C+1
        for E,A,x,y in z:
            if A<best:
                best=A
                pool.append((E,i,A,x,y))
    pool.sort()
    values={}
    cost=0
    ans=None
    snapshots=[]
    for j,(E,i,A,x,y) in enumerate(pool):
        cost+=A-values.get(i,(0,))[0]
        values[i]=A,x,y
        if len(values)<d or (j+1<len(pool) and pool[j+1][0]==E):continue
        if ans is None or better(E,cost,*ans,H):
            ans=E,cost
            winner=values.copy()
        snapshots.append((E,cost))
    with localcontext() as ctx:
        ctx.prec=70
        def value(e,a):return e+H*D*(Decimal(a)/2).sqrt()
        assert min(value(*v) for v in snapshots)==value(*ans)<=value(e,a)
    fit=[]
    for i,(N,p,q) in enumerate(rows):
        _,x,y=winner[i]
        fit.append((N,-x if p<0 else x,-y if q<0 else y))
    assert measure(fit)==ans
    return fit,dict(s=s,U=U,T=T,R=R,pairs=seen,events=len(pool),thresholds=len(snapshots))

def small():
    C=5
    fixed=list(product(range(C+1),repeat=2))
    def point(N):
        x,y=min(fixed,key=lambda z:abs(D*z[0]*z[1]-N))
        return N,min(x,y),max(x,y)
    for H in [1,3]:
        for Ns in product([0,D//3,2*D,15*D+1,24*D-1,25*D],repeat=2):
            w,_=solve([point(N) for N in Ns],C,H)
            def loss(rows):
                e,a=measure(rows)
                return e+H*D*(Decimal(a)/2).sqrt()
            assert loss(w)==min(loss([(N,*p) for N,p in zip(Ns,v,strict=True)])
                                 for v in product(fixed,repeat=2))

def main():
    small()
    roles=defaultdict(dict)
    for r in csv.DictReader((c.data/'qwen-gates/slices.csv').open()):
        a=r['tensor'].split('.')
        if a[-3]=='self_attn' and a[-2] in ('q_norm','k_norm'):
            roles[r['model'],int(a[-4])][a[-2][0]]=c.get(r)
    layers,certs,summary=[],[],[]
    groups=defaultdict(list)
    for v in csv.DictReader((c.data/'plain-gains/layers.csv').open()):
        if (v['budget'],v['code'])!=('6','fit'):continue
        model=v['model']
        bits,l,n,C=map(int,[v['bits'],v['layer'],v['n'],v['C']])
        W=[roles[model,l][k] for k in 'qk']
        arms,rot,r,_=c.analyze(W,n,C)
        assert min(min(abs(p),abs(q)) for _,p,q in arms['fit'])>0
        key=dict(model=model,bits=bits,layer=l,n=n,C=C)
        arms['head'],cuts=solve(arms['fit'],C,h)
        certs.append(dict(**key,**cuts))
        for tag,rows in arms.items():
            e,a=measure(rows)
            scaling=256/(n*n*h*h)
            M=scaling*e/D
            L=scaling*h*sqrt(a/2)
            B=scaling*len(rows)*h*h/4
            eff=np.array([v+list(t) for v,t in zip(rot,zip(*[(p,q) for _,p,q in rows]),strict=True)],'<i4')
            digest=c.sha(eff)
            if tag=='fit':assert digest==v['sha256']
            gap=c.gap(max(r,int(abs(eff[:,64:]).max())))
            assert gap<2**bits
            z=dict(**key,code=tag,sha256=digest,gap=gap,error=e,energy=a,
                   diagonal=M,linear=L,cross=B,envelope=M+L+B,**c.metrics([(n,rows)]))
            layers.append(z)
            groups[model,bits,tag].append((z,n,rows))
    assert len(layers)==144 and len(groups)==16
    for (model,bits,tag),items in groups.items():
        def mean(k):return sum(z[k] for z,_,_ in items)/len(items)
        summary.append(dict(model=model,bits=bits,code=tag,diagonal=mean('diagonal'),
             linear=mean('linear'),cross=mean('cross'),envelope=mean('envelope'),
             **c.metrics([(n,rows) for _,n,rows in items])))
        z=summary[-1]
        print(model,bits,tag,z['product_rel'],z['envelope'])
    c.out=out
    c.write('layers',layers)
    c.write('cuts',certs)
    c.write('summary',summary)

if __name__=='__main__':main()

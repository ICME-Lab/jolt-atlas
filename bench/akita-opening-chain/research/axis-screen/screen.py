"""Arithmetic screen for I0333. Run under Python -B. No proof timings."""
from pathlib import Path
from collections import defaultdict
from functools import cache
import csv
import hashlib
import os
import sys

for env in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[env]='1'
import numpy as np

here=Path(__file__).resolve()
sys.path.insert(0,str(here.parents[1]/'attention'))
from measure import public, clipped_dot

data=Path(sys.argv[1])
results=here.parents[2]/'results'
out=results/'axis-screen'
out.mkdir(exist_ok=True)
assert __debug__
for line in (results/'plateau-plans/sources.sha256').read_text().splitlines():
    digest,source=line.split()
    with (data/source).open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==digest
with (results/'attention/quotient.csv').open() as f:
    ref={(r['case'],int(r['layer']),int(r['head'])):r for r in csv.DictReader(f)}
cases=sorted({r[0] for r in ref})
assert len(cases)==9 and len(ref)==4032
unit=1<<20
threshold=63*unit
heads=[]
summary=[]
methods=('native','rotary','choice','square')

def save(name,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

@cache
def causal(n):
    return np.tri(n,dtype=bool)

def rotate(x):
    a,b=x[:64],x[64:]
    return np.concatenate((a+b,a-b))

def ordered(q,k,scale):
    i=q.argsort(axis=1,kind='stable')
    j=k.argsort(axis=1,kind='stable')
    x=np.take_along_axis(q,i,axis=1)
    y=np.take_along_axis(k,j,axis=1)
    f=np.zeros_like(x)
    f[:,1:]=np.cumsum(np.diff(x,axis=1)*(y[:,1:]+y[:,:-1]),axis=1)
    g=2*x*y-f
    assert not np.any((np.diff(x,axis=1)==0)&(np.diff(f,axis=1)!=0))
    assert not np.any((np.diff(y,axis=1)==0)&(np.diff(g,axis=1)!=0))
    a,b=np.empty_like(x),np.empty_like(y)
    np.put_along_axis(a,i,f*scale,axis=1)
    np.put_along_axis(b,j,g*scale,axis=1)
    return a[:64]+a[64:],b[:64]+b[64:]

def inspect(case,l,h,q,k):
    n=len(q)
    s=clipped_dot(q,k.T)
    live=causal(n)
    m=np.where(live,s,-(1<<54)).max(axis=1)
    d=m[:,None]-s
    off=(d>=threshold)&live
    v=ref[case,l,h]
    pairs=n*(n+1)//2
    zeros=int(off.sum())
    assert pairs==int(v['pairs']) and zeros==pairs-int(v['nonzero'])
    assert np.count_nonzero((d==0)&live)==int(v['zero_gap'])
    assert d[live].max()==int(v['max_gap'])
    q,k=np.ascontiguousarray(q.T),np.ascontiguousarray(k.T)
    M=int(max(abs(q).max(),abs(k).max()))
    # Conservative signed-64 guard for the whole population, including pair rotations.
    assert M<1<<23 and 128*n*80*M*M < 1<<62
    f,g=ordered(q,k,2)
    r,t=ordered(rotate(q),rotate(k),1)
    normal=(f+g).sum(axis=1)
    rotated=(r+t).sum(axis=1)
    pick=rotated<normal
    w=pick[:,None]
    a=np.where(w,r,f)
    b=np.where(w,t,g)
    assert (a+b).sum()==np.minimum(normal,rotated).sum()
    diff=(q-k).sum(axis=1,keepdims=True)
    z=(2*diff+n)//(2*n)
    assert abs(2*(diff-n*z)).max()<=n
    u=2*(q*q-2*q*z)
    v=2*(k+z)**2
    for method,(ql,kl),switch in zip(methods,((f,g),(r,t),(a,b),(u,v)),(0,64,pick.sum(),0)):
        L,R=ql.sum(axis=0),kl.sum(axis=0)
        A=4*(m-threshold)-L
        assert int(max(abs(A).max(),abs(R).max())) < 1<<58
        assert np.all(L[:,None]+R>=4*s)
        mark=(A[:,None]>=R)&live
        assert not (mark&~off).any()
        count=int(mark.sum())
        rows=int(mark.any(axis=1).sum())
        keys=int(mark.any(axis=0).sum())
        floor=R.min()
        a1=(A-floor)//(4*unit)
        b1=-((floor-R)//(4*unit))
        fine=(a1[:,None]>=b1)&live
        coarse=((a1[:,None]//16)>=-((-b1)//16))&live
        assert not (fine&~mark).any() and not (coarse&~fine).any()
        heads.append(dict(case=case,T=n,layer=l,head=h,method=method,pairs=pairs,
            zeros=zeros,switch=int(switch),budget=int(4*(m-threshold).sum()),
            charge=int(L.sum()+R.sum()),skip=count,bin1=int(fine.sum()),bin16=int(coarse.sum()),
            rows=rows,keys=keys,axis_max=int(max(abs(A).max(),abs(R).max())),
            net8=count-6*(rows+keys),net16=2*count-6*(rows+keys)))

def summarize(case,rows):
    blocks=defaultdict(list)
    for r in rows:
        blocks[r['layer'],r['head']].append(r)
    assert len(blocks)==448 and all(len(g)==4 for g in blocks.values())
    for method in methods+('bestSkip','best8','best16'):
        if method in methods:
            selected=[r for r in rows if r['method']==method]
        else:
            by={'bestSkip':'skip','best8':'net8','best16':'net16'}[method]
            selected=[]
            for group in blocks.values():
                r=max(group,key=lambda x:x[by])
                if r[by]<=0:
                    r={**r,**dict.fromkeys(('skip','bin1','bin16','rows','keys','net8','net16'),0),
                       'method':'off'}
                selected.append(r)
        counts={k:sum(r[k] for r in selected) for k in
            ('pairs','zeros','skip','bin1','bin16','rows','keys','net8','net16')}
        bins={k:sum(r['method']==k for r in selected) for k in methods+('off',)}
        top=sorted((r['skip'] for r in selected),reverse=True)
        row=dict(case=case,T=selected[0]['T'],method=method,**counts,
                 hits=sum(x>0 for x in top),top16=sum(top[:16]),top64=sum(top[:64]),
                 **bins)
        summary.append(row)
        if method in ('choice','best8'):
            print(case,method,counts,flush=True)

for name in cases:
    start=len(heads)
    for layer,n,Q,K,_,lookup,_ in public(data,name):
        assert lookup[0]==127 and all(lookup[:63]>0) and not lookup[63:].any()
        for head in range(16):
            inspect(name,layer,head,Q[:,head],K[:,head//2])
    summarize(name,heads[start:])
    save('heads',heads)
    save('summary',summary)
assert len(heads)==4*len(ref)
print('ok',len(heads),len(summary))

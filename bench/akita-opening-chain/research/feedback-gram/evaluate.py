"""Exact conditional-moment propagation on bias-only inputs."""
from pathlib import Path
from math import sqrt
from tempfile import TemporaryDirectory
import csv,subprocess
import numpy as np
root=Path(__file__).resolve().parent
data=root.parents[1]/'results'
out=data/'feedback-gram'
def save(f,rows):
    with (out/(f+'.csv')).open('w',newline='') as s:
        w=csv.DictWriter(s,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
src=[r for r in csv.DictReader((data/'retention-energy/heads.csv').open()) if int(r['N'])==4096]
assert len(src)==1728*8
jobs=''.join(' '.join(r[k] for k in ['W','inc','true','N'])+'\n' for r in src)
with TemporaryDirectory() as tmp:
    exe=Path(tmp)/'gram'
    subprocess.run(['clang++','-O3','-std=c++17','-Wall','-Wextra','-Werror',str(root/'gram.cpp'),
                    '-o',str(exe)],check=True)
    result=subprocess.run([str(exe)],input=jobs,text=True,stdout=subprocess.PIPE,check=True)
rows=[]
for r,line in zip(src,result.stdout.splitlines(),strict=True):
    end,s,*nums=line.split()
    assert end==r['end'] and s==r['s']
    for K,(ee,ey,yy) in zip([1,16,128],np.array(nums,float).reshape(3,3),strict=True):
        d=2**(-float(r['true']))
        q=d*d*(1-.75/K)
        target=.25*(1-q**4096)/(1-q)
        bound=float(r['total'])*float(r['baseline'])
        assert 0<=ee<=bound**2+1e-12 and abs(target/yy-1)<1e-10
        assert ey**2<=ee*yy+1e-12 and np.isfinite(ee+ey+yy)
        rows.append({k:r[k] for k in ('model','layer','head','N','W','H','expired')}|
                    dict(K=K,error2=ee,cross=ey,ref2=yy,bound=bound,relative=sqrt(ee/yy)))
save('heads',rows)
summary=[]
for model in sorted(set(x['model'] for x in rows)):
    for K in (1,16,128):
        items=[x for x in rows if x['model']==model and x['K']==K]
        a=np.array([x['relative'] for x in items]).reshape(-1,8)
        best=a.min(1)
        for j in range(8):
            v=items[j::8]
            assert all(int(x['W'])==j+5 for x in v)
            e=a[:,j]
            summary.append(dict(model=model,K=K,W=j+5,H=2**(12-j),heads=len(e),
               mean=e.mean(),median=np.median(e),q95=np.percentile(e,95),peak=e.max(),
               better12=int((e<a[:,-1]).sum()),ties12=int((e==a[:,-1]).sum()),
               minima=int((e==best).sum()),per_head_mean=best.mean(),
               pooled=sqrt(sum(x['error2'] for x in v)/sum(x['ref2'] for x in v))))
        print(model,K,'mean q95 peak pooled',*[min((z[k],z['W']) for z in summary[-8:])
                  for k in ('mean','q95','peak','pooled')])
save('summary',summary)

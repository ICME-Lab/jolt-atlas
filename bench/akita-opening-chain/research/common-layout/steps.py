"""Exact envelope on the registered predecessor table for g26, Q20."""
from pathlib import Path
import numpy as np
import csv,hashlib,math,sys
out=Path(sys.argv[1])
rows=[]
A=1<<20
for k in (16,19,24,26,28,32,40):
    t=64*math.sqrt(128)*(k/16)**2
    e=np.floor(A*np.exp(-np.arange(131072)/t)+.5).astype('<i4')
    f=np.concatenate([np.array([A+1]),e[:-1]])
    d=f-e
    assert (d>=0).all() and f[-1]==0
    bound=int((e[d>1]//(d[d>1]-1)).min())
    assert (bound*(d-1)<=e).all()
    i=int(np.where((bound+1)*(d-1)>e)[0][0])
    if k==26:assert bound>=1900
    for n in (128,512,1024,2048,4096):
        limit=n-1+A//bound
        rows.append(dict(unit=k,length=n,step=t,ratio=bound,next_fails=i,
                         current=int(e[i]),previous=int(f[i]),max_delta=int(d.max()),
                         slack_sum_at_most=limit,bits=limit.bit_length(),tv=(n*.5+limit)/A,
                         sha256=hashlib.sha256(e).hexdigest()))
with (out/'steps.csv').open('w',newline='') as stream:
    w=csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
for r in rows:
    if r['length']==1024:print(r['unit'],r['ratio'],r['next_fails'],r['slack_sum_at_most'],r['tv'])

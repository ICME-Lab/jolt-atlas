"""How many actual high multiples are covered by whole time columns?"""
from pathlib import Path
import csv,hashlib,struct,sys
import numpy as np
if not __debug__:raise RuntimeError('enable checks')
from disclosure import cases,read,save,out
K=1024
N=112*K
def extract(b,T,expected):
    if b.startswith(b'Q3pair02'):b=b[16:]
    assert b.startswith((b'Q3cuda01',b'Q3cuda02'))
    j=9
    for _ in range(57*T):
        d=struct.unpack_from('<Q',b,j)[0]
        k=b[j+20]
        j+=21+(8+3*k if k else 0)+K*int(d>2**32)
    parts=[]
    count=0
    for u in range(112):
        n=struct.unpack_from('<I',b,j)[0]
        j+=4
        row=np.frombuffer(b,[('i','<u4'),('v','i1')],n,j)
        idx=row['i'].astype(int)
        val=row['v'].astype(int)
        assert np.all(idx<T*K) and np.all(idx[1:]>idx[:-1]) and np.all((abs(val)>0)&(abs(val)<=32))
        count+=n
        parts.append(np.stack([u*K+idx%K,idx//K,val]))
        j+=n*5+(64*T if u%4<3 else 160*T)
    assert 448+count*5==expected
    return np.concatenate(parts,axis=1)
def ranked(x):return np.argsort(-x,kind='stable')
def curve(x):return np.cumsum(x[ranked(x)])
def digest(x):return hashlib.sha256(x.astype('<u4').tobytes()).hexdigest()
summary=[];cover=[];grid=[];heights=[]
sizes={row['case']:row for row in read(out/'sizes.csv')}
points={}
for key,b,req,trace in cases(*map(Path,sys.argv[1:])):
    row=sizes[key]
    t=int(row['live'])
    ids,steps,v=extract(b,t,int(row['qkv']))
    n=len(v)
    counts=np.bincount(ids,minlength=N)
    per=np.bincount(steps,minlength=t)
    blocks=counts.reshape(112,K)
    by=blocks.sum(axis=1)
    top=ranked(counts)
    freq=curve(counts)
    rec=dict(case=key,live=t,count=n,active=np.sum(counts>0),peak=counts.max(),max_digit=abs(v).max(),
             row_median=np.median(per),row_peak=per.max(),planes=np.sum(by>0),dense_channels=np.sum(counts==t),
             selected90=np.searchsorted(freq,.9*n)+1,selected99=np.searchsorted(freq,.99*n)+1,
             selected999=np.searchsorted(freq,.999*n)+1)
    summary.append(rec)
    points[key]=(counts,by)
    for val,num in zip(*np.unique(v,return_counts=True)):
        heights.append(dict(case=key,digit=val,n=num))
    # Group adjacent channels per plane, with capacity in whole 1024-channel planes.
    for step in (1,2,4,8,16,32,64,128,256,512,1024):
        x=blocks.reshape(-1,step).sum(axis=1)
        order=ranked(x)
        total=np.cumsum(x[order])
        for planes in (1,2,4,8,16,32,56):
            cap=planes*K//step
            used=min(cap,int(np.sum(x>0)))
            left=n-total[used-1]
            grid.append(dict(case=key,step=step,planes=planes,used=used,left=left,
                             list_B=int(left)*5+448,index_B=used*(3 if step==1 else 2)+4))
    if key in ('vfresh','sample','p1001','constant','shape1024','shape513'):
        print(key,rec,flush=True)
train=points['vfresh'][0]
for key,(x,y) in points.items():
    n=x.sum()
    for k in (64,128,256,512,768,1024,1536,2048,3072,4096,8192,16384):
        sel=ranked(x)[:k]
        ref=ranked(train)[:k]
        m=min(k,int(np.sum(x>0)))
        cover.append(dict(case=key,k=k,n=n,chosen=m,exact_left=n-x[sel].sum(),static_left=n-x[ref].sum(),
                          active_groups=len(set((sel[:m]//K).tolist())),stored_sha256=digest(np.sort(sel[:m]))))
for name,rows in [('counts',summary),('tiles',grid),('channels',cover),('digits',heights)]:
    save('carry-'+name,rows)

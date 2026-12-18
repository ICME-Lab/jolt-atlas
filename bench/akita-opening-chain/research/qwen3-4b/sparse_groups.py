"""One contiguous-key partition per sampled row. No assumption about other queries."""
import csv, math, sys
from pathlib import Path
import numpy as np

src,dest=map(Path,sys.argv[1:])
rows=[]
for units,first_zero in [(4096,17230),(32768,21205)]:
    for n in [1024,4096,8192,16384]:
        g=np.fromfile(src/f'{n}-{units}.gaps','<i4').reshape(144,n)
        assert np.all((0<=g)&(g<131072))
        active=g<=first_zero
        alpha=active.mean()
        for width in [1,2,4,8,16,32,64,128,256,512,1024]:
            keep=active.reshape(len(g),-1,width).any(axis=2)
            marked=np.repeat(keep,width,axis=1)
            tag=np.arange(1,n+1,dtype=np.int64)
            # Two independent small coefficient factors and an arbitrary high row.
            lo=np.arange(width,dtype=np.int64)%13-6
            hi=np.arange(keep.size,dtype=np.int64).reshape(keep.shape)%17-8
            q=(hi[:,:,None]*lo).reshape(g.shape)
            full=(q*tag*marked).sum()
            compressed=(keep*hi*(np.arange(0,n,width)*lo.sum()+lo@tag[:width])).sum()
            assert full==compressed and np.all(active<=marked)
            rows.append(dict(mass=units,n=n,width=width,rows=len(g),cells=g.size,live=int(active.sum()),
                             kept=int(marked.sum()),groups=int(keep.sum()),active_share=alpha,
                             fraction=keep.mean(),groups_per_site=keep.sum()/g.size))
with (dest/'groups.csv').open('w') as f:
    out=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
for m in [4096,32768]:
    for n in [1024,4096,8192,16384]:
        r=[x for x in rows if x['mass']==m and x['n']==n]
        print(m,n,' '.join(f"{x['fraction']:.3f}" for x in r[:8]))
        for charge in [1,2,4,8]:
            cost=lambda u:u['fraction']+charge*u['groups_per_site']
            v=min(r,key=cost)
            print(f"{charge}x:{v['width']} {cost(v):.3f}",end='  ')
        print()

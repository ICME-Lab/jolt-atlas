"""Compare row quantizers at fixed logits. Longer rows duplicate the score vector verbatim."""
import csv
from pathlib import Path
import math
import sys
import numpy as np

root, target = map(Path,sys.argv[1:3])
heads = 1152
width = 1024
tau = 64*math.sqrt(128)*(26/16)**2
profiles = [4096,8192,16384,32768]
tables = {m:np.array([math.floor(m*math.exp(-g/tau)+0.5) for g in range(1<<17)]+[m+1],
                    dtype=np.int32) for m in profiles}
columns = []
perhead = []
for slot,case in enumerate(['history','space']):
    x = np.fromfile(root/f'exact-{slot}.bin.rows',dtype='<i4').reshape(heads,width)
    assert np.all((0<=x)&(x<131072))
    offset=x.min(axis=1)
    gap=x-offset[:,None]
    ii=np.arange(heads)
    q=np.exp(-gap/tau)
    q/=q.sum(axis=1,keepdims=True)
    for copies in [1,4,8,16]:
        prob=q/copies
        for m in profiles:
            table=tables[m]
            def read(g):
                return table[np.minimum(g,131071)]
            lo=np.full(heads,-1,dtype=np.int32)
            hi=np.full(heads,32768,dtype=np.int32)
            while np.any(lo+1<hi):
                mid=(lo+hi)//2
                smaller=read(gap+mid[:,None]).sum(axis=1)*copies<=m
                lo=np.where(smaller,lo,mid)
                hi=np.where(smaller,mid,hi)
            if m==4096 and copies==1:
                assert np.array_equal(hi,offset)
            g=gap+hi[:,None]
            e,f=read(g),read(g-1)
            fill=m-copies*e.sum(axis=1)
            inc=f-e
            upto=np.cumsum(inc,axis=1)
            total=upto[:,-1]
            assert np.all((0<=fill)&(fill<copies*total))
            full,left=np.divmod(fill,total)
            pivot=(upto<=left[:,None]).sum(axis=1)
            r=left-upto[ii,pivot]+inc[ii,pivot]
            assert np.all((0<=r)&(r<inc[ii,pivot])&(pivot<width)&(full<copies))
            before=np.arange(width)[None,:]<pivot[:,None]
            selected=np.where(before,f,e)
            selected[ii,pivot]+=r.astype(np.int32)
            assert np.all(full*f.sum(axis=1)+selected.sum(axis=1)+(copies-full-1)*e.sum(axis=1)==m)
            assert np.all((full==0)|(hi>0)) and np.all((g>0)|~before)
            ee=np.abs(e/m-prob)
            ef=np.abs(f/m-prob)
            ep=np.abs(selected/m-prob)
            diag=(copies*ee.sum(axis=1)-ee[:,-1]+np.abs((e[:,-1]+fill)/m-prob[:,-1]))/2
            prefix=((copies-full-1)*ee.sum(axis=1)+full*ef.sum(axis=1)+ep.sum(axis=1))/2
            # Also check a direct expanded replay of one head per block.
            for i in range(0,heads,32):
                a=np.tile(e[i],copies)
                b=np.tile(f[i],copies)
                p=np.tile(prob[i],copies)
                a[-1]+=fill[i]
                assert abs(np.abs(a/m-p).sum()/2-diag[i])<1e-10
                a[-1]-=fill[i]
                j=0
                room=int(fill[i])
                while b[j]-a[j]<=room:
                    room-=int(b[j]-a[j])
                    a[j]=b[j]
                    j+=1
                a[j]+=room
                assert j==full[i]*width+pivot[i] and room==r[i]
                assert abs(np.abs(a/m-p).sum()/2-prefix[i])<1e-10
            record=dict(case=case,copies=copies,mass=m,rows=heads,max_gap=int(g.max()),
                        out_of_table=int((g.max(axis=1)>=131072).sum()),
                        all_diagonal=int((fill==m).sum()),mean_fill=float(fill.mean()),
                        mean_residual=float(r.mean()),max_residual=int(r.max()),
                        both_zero=float((f==0).mean()),better=int((prefix<diag-1e-12).sum()),
                        worse=int((prefix>diag+1e-12).sum()))
            for name,a in [('diag',diag),('pivot',prefix)]:
                for k,z in [('mean',a.mean()),('median',np.median(a)),('p95',np.quantile(a,.95)),('max',a.max())]:
                    record[name+'_'+k]=float(z)
            columns.append(record)
            for i in range(heads):
                perhead.append((case,copies,m,i//32,i%32,hi[i],fill[i],full[i]*width+pivot[i],r[i],
                                diag[i],prefix[i],g[i].max()))
with (target/'row-summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=columns[0],lineterminator='\n')
    w.writeheader()
    w.writerows(columns)
with (target/'row-samples.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('case copies mass layer head shift fill pivot residual diag_tv pivot_tv max_gap'.split())
    w.writerows(perhead)

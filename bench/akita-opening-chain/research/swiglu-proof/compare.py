"""Paired complete-request statistics. Compare mean costs on the same workload."""
from pathlib import Path
import csv, sys
import numpy as np

out=Path(sys.argv[1])
bits=sys.argv[2]
def read(action):
    with (out/f'{action}-{bits}.csv').open() as f:return list(csv.DictReader(f))

def save(name,rows):
    with (out/f'{name}-{bits}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

rng=np.random.default_rng(3443)
pair,stages=[],[]
for action in ('prove','verify'):
    data=read(action)
    a,b=([r for r in data if r['mode']==mode] for mode in ('virtual','activation'))
    assert len(a)==len(b)==64
    for i,(u,v) in enumerate(zip(a,b,strict=True)):
        assert int(u['index'])==i and int(u['order'])==(i+int(bits=='20e'))%2 and int(v['order'])==1-int(u['order'])
        assert all(u[k]==v[k] for k in ('index','item','inputs','padded','stage'))
        if action=='prove':
            assert u['side']==v['side'] and u['extra']==v['extra']
    measures=[]
    for group in (a,b):
        def col(k):return np.array([float(r[k]) for r in group])
        vec={k:col(k) for k in group[0] if k not in 'index item inputs padded stage order mode'.split()}
        vec['total']=vec['warm']+vec['read']+vec['setup']+vec['io']
        if action=='prove':
            vec['after_prepare']=vec['warm']-vec['prepare']
            vec['proof_plus_side']=vec['packet']+vec['side']
            vec['declared_rows']=28*1024*6*col('inputs')
        measures.append(vec)
    width=col('padded')
    for label,mask in [('all',width>0),*((k,width==k) for k in (256,512,1024)),
                      ('virtual_first',(np.arange(64)+int(bits=='20e'))%2==0),('activation_first',(np.arange(64)+int(bits=='20e'))%2==1)]:
        n=int(mask.sum())
        ix=rng.integers(0,n,(30000,n))
        for k in measures[0]:
            x,y=(vec[k][mask] for vec in measures)
            row=dict(action=action,width=label,metric=k,n=n,virtual_mean=x.mean(),activation_mean=y.mean(),
                     virtual_median=np.median(x),activation_median=np.median(y),
                     virtual_p95=np.percentile(x,95),activation_p95=np.percentile(y,95),
                     virtual_max=x.max(),activation_max=y.max(),smaller=int(sum(x<y)))
            stages.append(row)
            if k not in ('warm','after_prepare','total','wall','proof_plus_side','packet','rss'):continue
            s,t=x[ix].mean(1),y[ix].mean(1)
            lo,hi=np.percentile(s/t,[2.5,97.5])
            l,h=np.percentile(s-t,[2.5,97.5])
            pair.append(dict(**row,ratio=x.sum()/y.sum(),lo=lo,hi=hi,difference=(x-y).mean(),diff_lo=l,diff_hi=h))
            if k=='warm':
                print(action,label,n,*(round(v,5) for v in (x.mean(),y.mean(),x.sum()/y.sum(),lo,hi)))
save('means',stages)
save('paired',pair)

"""I0455. Compare readers on the two forms of each frozen proof."""
from pathlib import Path
import sys
import numpy as np

baseline=Path(__file__).resolve().parent.parent/'swiglu-proof'/'trials.py'
action=sys.argv[1]
assert action in ('time','check')
fast,saved=map(lambda p:Path(p).resolve(),sys.argv[7:9])
sys.argv[1]='time'
exec(baseline.read_text().split("if kind=='check':\n    rows=[]")[0])
assert size=='21' and fast!=binary
rows=[]
if action=='check':
    binary=fast
    for m in modes:
        adversarial(m,137,rows)
        fixture=next(r for r in read('constant-suffix/check.csv') if r['mode']==m)
        assert all(sha(k)==fixture[k+'_sha256'] for k in ['packet','side'])
    save('checks',rows)
    sys.exit(0)

control={(int(r['index']),r['mode']):r for r in read('constant-suffix/time.csv')}
refs=[r for r in read('swiglu-quality/items.csv') if r['mode']=='v16']
assert len(control)==128 and len(refs)==64
for i,ref in enumerate(refs):
    n=int(ref['t'])
    assert all(sha(data/f'{k}-{i}')==ref[k+'_sha256'] for k in ('h','y'))
    stage=pin(i,n)
    for m in modes[::1-2*((i//2)%2)]:
        stored=control[i,m]
        assert stored['stage']==stage and stored['item']==ref['item'] and int(stored['inputs'])==n
        for f in ('packet','side'):
            Path(f).write_bytes((saved/f'{f}-{m}-{i}').read_bytes())
            assert sha(f)==stored[f+'_sha256']
        order=(i+int(m=='activation'))%2
        pair={}
        for label,name in [('ordinary',binary),('split',fast)][::1-2*order]:
            args=command('verify',i,n,m,stage)
            args[0]=str(name)
            pair[label]=run(args,'verify')
        assert all(sha(f)==stored[f+'_sha256'] for f in ('packet','side'))
        entry=dict(index=i,item=ref['item'],mode=m,inputs=n,split_first=order,stage=stage,
                   packet_sha256=stored['packet_sha256'],side_sha256=stored['side_sha256'])
        for label in ('ordinary','split'):
            entry.update({label+'_'+k:v for k,v in pair[label].items()})
        rows.append(entry)
        print(i,m,entry['ordinary_warm'],entry['split_warm'],flush=True)
    save('time',rows)

rng=np.random.default_rng(3212)
totals=[]
for m in modes:
    for key in ('all','ordinary_first','split_first'):
        group=[r for r in rows if r['mode']==m and (key=='all' or r['split_first']==int(key=='split_first'))]
        ids=rng.integers(0,len(group),(30000,len(group)))
        def series(k):return np.array([float(r[k]) for r in group])
        for k in ('warm','wall','project','end','rss','tree','read'):
            a,b=series('ordinary_'+k),series('split_'+k)
            l,h=np.quantile(b[ids].sum(1)/a[ids].sum(1),[.025,.975])
            totals.append(dict(mode=m,sample=key,metric=k,n=len(group),control=a.mean(),
                          candidate=b.mean(),ratio=b.sum()/a.sum(),lo=l,hi=h,candidate_smaller=int((b<a).sum())))
ids=rng.integers(0,64,(30000,64))
for v,a in [('ordinary','ordinary'),('split','split'),('split','ordinary')]:
    for k in ('warm','wall'):
        def series(m,key):
            return np.array([float(r[key+'_'+k]) for r in rows if r['mode']==m])
        left,right=series('activation',a),series('virtual',v)
        l,h=np.quantile(right[ids].sum(1)/left[ids].sum(1),[.025,.975])
        totals.append(dict(mode='virtual/activation',sample=v+'/'+a,metric=k,n=len(left),
                       control=left.mean(),candidate=right.mean(),ratio=right.sum()/left.sum(),
                       lo=l,hi=h,candidate_smaller=int((right<left).sum())))
save('effects',totals)

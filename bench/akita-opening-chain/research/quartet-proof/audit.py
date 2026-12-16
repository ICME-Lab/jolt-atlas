from pathlib import Path
import csv,sys,statistics,math
root=Path(sys.argv[1])
d=list(csv.DictReader((root/'time.csv').open()))
p=list(csv.DictReader((root.parent/'answer-proof/fixed.csv').open()))
orig={r['index']:r for r in csv.DictReader((root.parent/'constant-suffix/time.csv').open()) if r['mode']=='virtual'}
assert len(d)==3*len(p)==192 and len(orig)==len(p)
names=('literal','shared','quartet')
def pick(i,name):return next(r for r in d if int(r['index'])==i and r['mode']==name)
for i,t in enumerate(p):
    v=[pick(i,name) for name in names]
    a,b,c=v
    assert sorted(r['order'] for r in v)==['0','1','2']
    assert a['packet_sha256']==b['packet_sha256']==orig[str(i)]['packet_sha256']!=c['packet_sha256']
    for r in v:
        assert r['verified']=='1'
        assert all(r[k]==orig[str(i)][k] for k in ['stage','side_sha256'])
        assert all(r[k]==orig[str(i)]['short_'+k] for k in ['ranges','early_bytes','late_bytes'])
        assert all(r[k]==t[k] for k in ['item','index','inputs'])
    assert int(c['red_bytes'])-int(a['red_bytes'])==10752
print('verified',len(d),'targets',sum(int(r['response']) for r in p),'inputs',sum(int(r['inputs']) for r in p))
out=[]
for name in names:
    z=[r for r in d if r['mode']==name]
    for k in ['tree','warm','wall','prepare','reader_warm','reader_wall','reader_tree','rss','reader_rss','packet','opening_bytes','side','combined']:
        a=[float(r[k]) if k!='combined' else int(r['packet'])+int(r['side']) for r in z]
        rec=dict(mode=name,metric=k,n=len(a),mean=statistics.mean(a),sd=statistics.stdev(a),median=statistics.median(a),low=min(a),high=max(a))
        out.append(rec)
        if k in ['tree','warm','wall','reader_warm','rss','packet','combined']:print(name,k,*(round(rec[x],5) for x in ['mean','sd','high']))
for v in csv.DictReader((root/'effects.csv').open()):
    a,b=v['test'],v['control']
    k=v['metric']
    subset=v['subset']
    pairs=[(pick(i,a),pick(i,b)) for i in range(64)]
    if subset!='all':pairs=[(x,y) for x,y in pairs if (x['order']<y['order'])==(subset=='first')]
    ratio=sum(float(x[k]) for x,y in pairs)/sum(float(y[k]) for x,y in pairs)
    assert len(pairs)==int(v['n']) and math.isclose(ratio,float(v['ratio']),abs_tol=1e-12)
    if k in ['warm','tree'] or subset=='all' and k in ['rss','reader_warm','packet']:
        print(a,b,subset,len(pairs),k,*(round(float(v[col]),5) for col in ['ratio','lo','hi','smaller']))
with (root/'distribution.csv').open('w') as f:
    w=csv.DictWriter(f,out[0],lineterminator='\n')
    w.writeheader()
    w.writerows(out)

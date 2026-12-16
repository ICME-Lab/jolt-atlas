"""Check timed trials against independent direct projections and prior audit."""
import sys,csv
import statistics as st
from pathlib import Path
p=Path(sys.argv[1])
read=lambda s:list(csv.DictReader((p/s).open()))
check=read('checks.csv')
data=read('trials.csv')
ref=(p/'answers').read_bytes()
assert len(ref)==256 and len(check)==32 and len(data)==64
arms=['plain16-22','three10-22','square5-24','split10-22']
for i in range(8):
    group=[x for x in check if x['trial']==str(i)]
    assert sorted(r['arm'] for r in group)==sorted(arms)
    for r in group:
        j=i*32+16*int(r['arm']==arms[0])
        assert bytes.fromhex(r['target'])==ref[j:j+16]
    assert len({(x['z'],x['target']) for x in group if i==0 or x['arm']!=arms[0]})==1
for r in data:
    a,=[t for t in check if t['arm']==r['arm'] and t['trial']==r['trial']]
    assert all(a[k]==r[k] for k in a)
    assert int(r['bytes'])==int(r['pcs_bytes'])+int(r['reduction_bytes'])
    assert abs(float(r['warm'])-sum(float(r[k])for k in ('project','reduction','open')))<1e-7
out=[]
for i,arm in enumerate(arms):
    h=[r for r in data if r['arm']==arm]
    assert sorted((int(r['repeat']),int(r['trial']))for r in h)==[(t,j)for t in range(4)for j in range(4)]
    for k in ('vk','anchor_bytes','side_bytes','reduction_bytes'):
        assert len({r[k] for r in h})==1
    for g,items in [('all',h),('fine',[x for x in h if x['trial']=='0']),
                    ('general' if i else 'fixed',[x for x in h if x['trial']!='0'])]:
        v=lambda k:[float(x[k]) for x in items]
        out.append(dict(arm=arm,points=g,n=len(items),
              **{k:st.mean(v(k))for k in 'setup read prepare registration project reduction open verify warm anchor_bytes side_bytes reduction_bytes pcs_bytes bytes'.split()},
              sd=st.stdev(v('warm')),low=min(v('warm')),high=max(v('warm')),peak=max(v('rss'))))
with (p/'summary.csv').open('w')as f:
    d=csv.DictWriter(f,out[0],lineterminator='\n')
    d.writeheader()
    d.writerows(out)

"""Reconcile releases and non-overlapping Rust intervals for I0142."""
from pathlib import Path
import csv,json,sys
root,out=map(Path,sys.argv[1:])
def read(name):return json.loads((root/(name+'.json')).read_text())
stamps={k:read(k+'-releases')['release_ns'] for k in ('native','cuda')}
rows=read('cuda-checked')
native=read('native-checked')
ns=[list(map(int,r.split()[1:])) for r in (root/'cuda.log').read_text().splitlines() if r.startswith('ns ')]
assert len(ns)==len(rows)==len(native)==16
assert [r['case'] for r in rows]==[r['case'] for r in native]==['roomy','new']*8
for k,v in stamps.items():
    assert len(v)==8 and [b-a for a,b in zip(v,v[1:])]==read(k+'-releases')['spans_ns']
with (out/'baseline.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('pair native_ns akita_ns commit_ns reduction_ns opening_ns outside_ns'.split())
    for i in range(1,8):
        n,a=(stamps[k][i]-stamps[k][i-1] for k in ('native','cuda'))
        parts=list(map(sum,zip(*ns[2*i:2*i+2])))
        assert len(parts)==3 and sum(parts)<a
        w.writerow([i+1,n,a,*parts,a-sum(parts)])

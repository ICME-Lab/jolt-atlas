"""Reconstruct clique-cover ceilings from archived histograms."""
import csv
from collections import defaultdict
from pathlib import Path

assert __debug__
root=Path(__file__).resolve().parents[2]/'results'
def data(name):
    with (root/(name+'.csv')).open() as f:
        for r in csv.DictReader(f):
            yield {k:int(v) if v.isdigit() else v for k,v in r.items()}
def key(r):
    return r['case'],r['layer'],r['head']
ref={key(r):r for r in data('attention/quotient')}
achieved=defaultdict(dict)
for r in data('axis-screen/heads'):
    achieved[key(r)][r['method']]=r['skip']
groups=defaultdict(dict)
bycase=defaultdict(list)
for r in data('cell-conflicts/heads'):
    k=key(r)
    assert r['method'] not in groups[k]
    groups[k][r['method']]=r
    bycase[k[0],r['method']].append(r)
    assert ref[k]['pairs']==r['pairs'] and r['zeros']==r['pairs']-ref[k]['nonzero']
    hist={i:r['size'+str(i)] for i in range(1,9)}
    assert sum(i*v for i,v in hist.items())==r['zeros']
    a,b=divmod(r['zeros'],8)
    assert r['compared']==28*a+b*(b-1)//2
    assert sum(i*(i-1)//2*v for i,v in hist.items())<=r['incompatible']<=r['compared']
    for n in (1,2,4):
        assert r['max'+str(n)]==sum(min(i,n)*v for i,v in hist.items())
assert len(groups)==1344 and len(bycase)==15
for k,g in groups.items():
    assert len(g)==5
    e={m:r['incompatible'] for m,r in g.items()}
    assert e['scalar']>=e['rotary']>=e['eight']>=e['nested']
    assert e['rotary']>=e['liveRotary']
    assert max(achieved[k][m] for m in ('native','square'))<=g['scalar']['max1']
    assert max(achieved[k].values())<=min(g[m]['max1'] for m in g if m!='scalar')
for s in data('cell-conflicts/summary'):
    group=bycase.pop((s['case'],s['method']))
    assert len(group)==448
    for field in s.keys()-{'case','method'}:
        assert s[field]==sum(r[field] for r in group)
    print(s['case'],s['method'],'unavoidable',s['zeros']-s['max1'])
assert not bycase
print('ok',len(groups))

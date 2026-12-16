"""Within-panel, per-row latency. Timings include the same output checksum."""
import csv,sys,statistics
from pathlib import Path
out=Path(sys.argv[1])
read=lambda name:list(csv.DictReader((out/name).open()))
data=read('time.csv')
rows=[]
assert len(data)==162
for item in read('checks.csv'):
    same=[r for r in data if r['family']==item['family']]
    assert len(same)==27 and len({r['digest'] for r in same})==1
    def series(method):
        g=[r for r in same if r['method']==method]
        assert [int(r['rotation']) for r in g]==list(range(9))
        assert all(int(r['rows'])==int(item['rows'])==4096 for r in g)
        return [int(r['total_ns'])/4096 for r in g]
    ref=series('binary')
    for method in ('binary','bracket','sorted'):
        v=series(method)
        rows.append(dict(family=item['family'],method=method,ns=statistics.median(v),
                         min_ns=min(v),max_ns=max(v),ratio=statistics.median(v)/statistics.median(ref),
                         faster=sum(a<b for a,b in zip(v,ref,strict=True))))
with (out/'summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)

"""Summarize per-stage GPU clock stamps from the shift comparison."""
import csv,json
from pathlib import Path
from statistics import median
import sys

base=Path(sys.argv[1])
rows=[]
for cfg in json.loads((base/'requests.json').read_bytes()):
    if len(cfg['inputs'])!=5:continue
    tag=cfg['id']
    series=[]
    for line in (base/(tag+'.log')).read_text().splitlines():
        x=line.split()
        if x[0]=='anchors':
            assert list(map(int,x[1:]))==[0,360,367,371,406],x
        if x[0]=='work_ms':
            price=list(map(float,x[1:]))
        if x[0]=='stamps':
            ts=list(map(int,x[1:]))
            assert len(ts)==406 and ts==sorted(ts)
            dt=[(b-a)*1.e-6 for a,b in zip(ts,ts[1:])]
            v={'search':sum(price)}
            def row(names,first,repeat=1,pitch=0):
                for j,key in enumerate(names.split()):
                    v[key]=sum(dt[first+j+i*pitch] for i in range(repeat))
            row('qkv rotate qk soft av out norm ff down',0,36,10)
            row('exterior base wide bit commit header',360)
            row('word0 word1 counts',367)
            row('other weights gate_hist gap_hist packing late_commit guarded column',371)
            row('leaves ascent upper next last',379,5,5)
            row('discharge',404)
            series.append(v)
        if x[0]=='replay':
            assert int(x[1])+1==len(series)
            v['net_ms']=float(x[2])-v['search']
        if x[0]=='phase':v[x[1]]=float(x[2])
    assert len(series)==5
    rows.append(dict(id=tag,**{k:round(median(r[k] for r in series[2:]),4) for k in v}))
with (base/'parts.csv').open('w') as out:
    writer=csv.DictWriter(out,lineterminator='\n',fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

"""Recompute the matched full-packet replay statistics. No device required."""
import csv, json, statistics as st, sys
from pathlib import Path
if not __debug__:raise RuntimeError('enable assertions')
out=Path(sys.argv[1])
def load(name):
    with (out/(name+'.csv')).open() as f:return list(csv.DictReader(f))
runs=load('replay')
setups=load('setup')
packets={r['case']:r for r in load('packets')}
assert len(load('native-frames'))==6*16
assert len(runs)==80 and len(load('rejected'))==7
assert len(setups)==18
expected={'base':'basefresh','vector':'vfresh','pair':'fresh'}
rows=[]
for tag,key in expected.items():
    for block in ('0','1','both'):
        ns=[tag+b for b in (['0','1'] if block=='both' else [block])]
        data=[r for r in runs if r['run'] in ns and int(r['index'])>=2]
        assert len(data)==6*len(ns) and all(r['case']==key for r in data)
        def median(k):return st.median(float(r[k]) for r in data)
        phases=['range','exact','lookup','moments','matrix','trace','openings','pack']
        def part(prefix):
            return st.median(sum(float(r[prefix+x]) for x in phases) for r in data)
        measured=median('wall_ms')
        sizes={int(r['packet_B']) for r in data}
        assert len(sizes)==1
        row=dict(profile=tag,block=block,count=len(data),median_ms=round(measured,7),
                 min_ms=min(float(r['wall_ms']) for r in data),max_ms=max(float(r['wall_ms']) for r in data),
                 predictions_s=round(1001000/measured,4),packet_B=sizes.pop(),
                 reserved_B=max(int(r['reserved_B']) for r in data),lead_ms=round(median('lead'),7),
                 first_ms=round(part(''),7),second_ms=round(part('second_'),7) if tag=='pair' else 0,
                 return_ms=round(median('return'),7))
        rows.append(row)
        if block=='both':print(row)
base,v,p=rows[2::3]
assert 16+int(packets['fresh']['lead_B'])+int(packets['fresh']['first_B'])+int(packets['fresh']['second_B'])==p['packet_B']
assert int(packets['fresh']['lead_B'])+int(packets['fresh']['first_B'])==v['packet_B']
assert len({r['digest'] for r in load('verified')})==18
assert all(int(x['error'])==1 for x in load('rejected'))
print('extra bytes',p['packet_B']-v['packet_B'],'overheads',*(x['median_ms']/base['median_ms']-1 for x in (v,p)))
with (out/'summary.csv').open('w') as f:
    w=csv.DictWriter(f,rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)

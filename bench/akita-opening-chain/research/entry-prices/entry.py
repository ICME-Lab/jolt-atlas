"""Reconcile I0219 with the p1001 wire and compare conditional models."""
import csv
from fractions import Fraction
import lzma
from pathlib import Path
import sys

data, out = map(Path, sys.argv[1:])
out.mkdir(exist_ok=True, parents=True)

def save(name, rows):
    with (out / (name + '.csv')).open('w') as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

with lzma.open(data / 'score-options/contexts.csv.xz', 'rt') as f:
    reader = [r for r in csv.DictReader(f)
              if (r['policy'], r['case'], r['file']) == ('all120', 'p1001', 'reduction')]
with (data / 'round-prices/calls.csv').open() as f:
    calls = list(csv.DictReader(f))
assert [int(r['index']) for r in calls[:50]] == list(range(50))
draws = [r for r in reader if r['kind'] == '4']
assert len(draws) == 50 and len(calls) == 260
for r, c in zip(draws, calls):
    assert (r['stage'], r['round'], r['ext']) == (c['stage'], c['round'], c['elements'])
i = reader.index(draws[11])
segment = reader[i-1:i+6]
assert [(int(r['stage']), int(r['round']), int(r['kind']), int(r['encoded_B']), int(r['ext']))
        for r in segment] == [
    (4,11,3,32,0), (4,11,4,0,1), (0,2,4,0,10), (0,3,4,0,24),
    (0,4,4,0,9510), (80,0,3,16,0), (80,2,3,16,0)]
save('entry',segment)
n, t, a = 28, 1024, 1001
digits = (n*42*t + 149*9*a + 16383)//16384
panels = (t+26)//27
sizes = [('body products',n*12,10,10,0), ('vocabulary products',149,10,10,0),
         ('chosen vocabulary rows',a,0,0,0), ('embedding continuation',1,0,0,0),
         ('digit ranges',digits,0,0,24), ('padding scalar',1,0,0,0),
         ('gate coordinates',panels*9*21,0,0,18),
         ('gate span and congruence',panels*9*2,0,0,18)]
start = 1
layout = []
for role,count,r,b,d in sizes:
    # Interleave the last two roles by piece in the actual tag order.
    full = count//(panels*9) if d==18 else count
    pitch = 23 if d==18 else 0
    layout.append(dict(role=role, first_tag=start, tags_per_piece=full, stride=pitch,
                       pieces=panels*9 if pitch else 1, tags=count, row=r, time=b, digit=d))
    start += full
tags = [x['first_tag'] + j*x['stride'] + k for x in layout
        for j in range(x['pieces']) for k in range(x['tags_per_piece'])]
assert sorted(tags) == list(range(1,9511)) and max(tags) < 4**7
save('tags', layout)
q = (2**64 - 59)**2
rows = []
assert [i for i,r in enumerate(calls) if 'reserve' in r['role']] == [12,13]
for style in ['independent','tensor']:
    old = [int(r[style]) for r in calls]
    new = old.copy()
    new[12:14] = [10,24]
    # Keep the original conservative three units at each embedding
    # step outside the joint calculation, including the last step.
    joint = max(2,1+10,24) + old[14]
    for policy, ds in [('reserves',old),('separate',new),
                       ('contiguous entry',new[:11]+[joint]+new[15:])]:
        for t in (100,116,120,122,123,124,125,126,127,128):
            work = [((d<<t)//q).bit_length() for d in ds]
            cost = [Fraction(d, q<<w) for d,w in zip(ds,work)]
            rows.append(dict(tags=style, policy=policy, target=t, units=sum(ds), max_loss=max(ds),
                             responses=len(ds), guards=sum(w>0 for w in work),
                             expected_trials=sum(1<<w for w in work if w),
                             fixed_units128=float(sum(cost)*2**128),
                             peak_units128=float(max(cost)*2**128)))
save('prices',rows)
for r in rows:
    if r['target']==124: print(r)

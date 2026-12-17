"""I0639. Check the savings against a second, layer-by-layer decoder budget."""
from pathlib import Path
import csv
base=Path(__file__).resolve().parents[2]/'results/qwen3-row-cost'
def read(path):return list(csv.DictReader((base/path).open()))
if not __debug__:raise RuntimeError('enable checks')
def fields(depth):return 2*depth-int(depth>0)
def layer(depth):return 3*depth-fields(depth)
def net(d):return d*(d+1)//2+d
forecast=[]
for p in read('slab-plan.csv'):
    n=int(p['n'])
    r=8 if n>=256 else min(6,n.bit_length()-1)
    words=list(map(int,p['range_new'].split()))
    sites=list(map(int,p['sites_new'].split()))
    count=sum(layer(r+j) for j in range(16))
    assert count==16*r+136
    w=f=0
    for d in words:
        current=2+sum(fields(j)+2 for j in [*range(1,d),d-1])
        old=2+sum(3*j+2 for j in range(1,d+1))
        assert current==d*d+2*d and old-current==net(d)+2
        w+=old-current
    for d in sites:
        current=2+sum(fields(j)+4 for j in range(d))+fields(d)+2
        old=2+sum(3*j+4 for j in range(d))+3*d+2
        assert current==d*d+4*d+4 and old-current==net(d)
        f+=old-current
    reduction=sum(d*(d+1)//2 for d in words+sites)+16*r+120+2*len(words)
    forecast.append(dict(arm=p['arm'],n=n,root_depth=r,words_B=16*w,count_B=16*count,sites_B=16*f,
                         saved_B=16*(w+count+f),fewer_draws=len(words),fewer_degree_units=reduction))
assert [r['saved_B'] for r in forecast if r['n']==1024]==[38128,25152]
with (base/'weighted-plan.csv').open('w') as f:
    w=csv.DictWriter(f,forecast[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(forecast)

plans={r['n']:r for r in forecast if r['arm']=='joined'}
files=[]
for v in read('run85/slab-layout.csv'):
    if v['arm']!='joined':continue
    n=int(v['padded']);lane=int(v['lanes']);orig=int(v['new'])
    w=plans[n]
    for arm in ('weighted','contracted'):
        matrix=-78928 if arm=='contracted' else 0
        files.append(dict(case=v['case'],arm=arm,n=n,lanes=lane,original=orig,range_B=-w['words_B']-w['count_B'],
                        lookup_B=-w['sites_B'],matrix_B=matrix,predicted=orig+(matrix-w['saved_B'])*lane))
assert len(files)==36
with (base/'weighted-forecast.csv').open('w') as f:
    w=csv.DictWriter(f,files[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(files)

"""Paired empirical quality thresholds and unit-cost crossovers, no timing model."""
import csv
import sys
from pathlib import Path

import numpy as np

root=Path(sys.argv[1])
arms={}
for source in sys.argv[2:] or [root]:
    for r in csv.DictReader((Path(source)/'items.csv').open()):
        key=r['mode']
        item=int(r['item'])
        assert item not in arms.setdefault(key,{})
        arms[key][item]=r
ref=arms['base']
n=len(ref)
assert n and set(ref)==set(range(n))

def save(name,rows):
    with (root/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def interval(w,l):
    # Coefficients of (l + (n-w-l) X + w X^2)^n under the empirical law.
    # Integer polynomial multiplication and inverse CDF, including the atoms.
    f=np.array([l,n-w-l,w],object)
    p=np.array([1],object)
    k=n
    while k:
        if k&1:p=np.convolve(p,f)
        k//=2
        if k:f=np.convolve(f,f)
    assert sum(p)==n**n
    c=p.cumsum()*40
    return [(np.searchsorted(c,a*n**n)-n)*100/n for a in (1,39)]

def ceil2(t):return 1<<(int(t)-1).bit_length()

def costs(tag,m):
    # T includes all occupied logits inputs, through the last prediction.
    local=256 if tag=='sink128' else 0
    if tag.startswith('sink'):assert tag=='sink128'
    def pair(t):
        b=np.minimum(128,t)
        return (448-local)*t*(t+1)//2+local*(t*b-b*(b-1)//2)
    tri=pair(m)
    t=np.array(list(map(ceil2,m)))
    b=np.minimum(t,128)
    rect=(448-local)*t*t//2+local*t*b
    # Only the calibrated 192/256 case uses the occupied corner here.
    if not local:rect+=448*t//2
    return dict(inputs=m,generated=series(tag,'generated'),live=tri,
                lower_power=np.array(list(map(ceil2,tri))),padded_rectangles=rect,
                padded_power=np.array(list(map(ceil2,rect))))

def series(tag,k):
    return np.array([int(arms[tag][i][k]) for i in range(n)])

quality,work=[],[]
rng=np.random.default_rng(3016)
draw=rng.integers(0,n,(30000,n),dtype=np.int32)
def resample(v):return v[draw].sum(1)
views={}
for tag,rs in arms.items():
    assert set(rs)==set(ref)
    for i,r in rs.items():
        assert (r['question_sha256'],r['prompt'])==(ref[i]['question_sha256'],ref[i]['prompt'])
    t=series(tag,'prompt')+series(tag,'generated')-1
    assert np.array_equal(series(tag,'pairs'),448*t*(t+1)//2)
    views[tag]=costs(tag,t)
    for judge in ('correct','last'):
        a=series(tag,judge)
        for ref_tag in ('base','q10','shaped10','g26','group17','group17p10','sink128'):
            if ref_tag not in arms or tag==ref_tag:continue
            d=a-series(ref_tag,judge)
            gain,loss=int(sum(d==1)),int(sum(d==-1))
            lo,hi=interval(gain,loss)
            delta=100*(gain-loss)/n
            row=dict(mode=tag,reference=ref_tag,judge=judge,n=n,success=int(a.sum()),
                     gain=gain,loss=loss,pp=delta,lo=lo,hi=hi)
            for k in (1,3,5):
                row[f'observed_{k}']=int(delta>=-k)
                row[f'screen_{k}']='supported' if lo>=-k else ('below' if hi< -k else 'unresolved')
            quality.append(row)
# Resample each problem with all its successes, failures, lengths and arm assignments.
cnt={t:series(t,'correct') for t in arms}
totals={t:resample(c) for t,c in cnt.items()}
for key in views['base']:
    draws={t:resample(view[key]) for t,view in views.items()}
    for tag,v in views.items():
        for baseline in ('base','q10','shaped10','g26','group17','group17p10','sink128'):
            if baseline not in arms or baseline==tag:continue
            x,y=v[key],views[baseline][key]
            a,b=cnt[tag].sum(),cnt[baseline].sum()
            assert a*b>0 and np.all(totals[tag]*totals[baseline]>0)
            ratio=x.sum()*b/(y.sum()*a)
            z=draws[tag]*totals[baseline]/(draws[baseline]*totals[tag])
            lo,hi=np.percentile(z,[2.5,97.5])
            work.append(dict(mode=tag,reference=baseline,unit=key,total=x.sum(),success=a,
                        per_correct=x.sum()/a,ratio=ratio,lo=lo,hi=hi,unit_cost_crossover=1/ratio))
save('quality',quality)
save('work',work)
for r in quality:
    if r['reference']=='base' and r['judge']=='correct':print(r)

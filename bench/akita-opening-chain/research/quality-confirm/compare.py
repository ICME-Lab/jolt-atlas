"""E03049–E03050. Paired risk differences, simultaneous lower bounds and work."""
from pathlib import Path
from functools import lru_cache
import csv, sys
import numpy as np

@lru_cache(None)
def interval(n,w,l):
    # Differentiate the generating polynomial analytically. For p=f^n,
    # f p'=n f' p. Integer recurrence with no intermediate approximation.
    if not l:
        if not w:return 0.,0.
        a,b=interval(n,0,w)
        return -b,-a
    tie=n-w-l
    p,total=[l**n],n**n
    for k in range(2*n):
        a=tie*(n-k)*p[k]+(w*(2*n-k+1)*p[k-1] if k else 0)
        q,r=divmod(a,l*(k+1))
        assert r==0 and q>=0
        p.append(q)
    assert sum(p)==total
    a,b=None,None
    s=0
    for k,v in enumerate(p):
        s+=40*v
        if a is None and s>=total:a=(k-n)*100/n
        if s>=39*total:
            b=(k-n)*100/n
            break
    return a,b

# Return an upper probability numerator rounded out on the 2^-28 grid.
D=1<<28
@lru_cache(None)
def upper(n,x,tail):
    if x==n:return D
    def small(p):
        q=D-p
        v=q**n
        total=v
        for j in range(x):
            v=v*(n-j)*p//((j+1)*q)
            total+=v
        return total*6000<=tail*(D**n)
    a,b=0,D
    while a+1<b:
        m=(a+b)//2
        if small(m):b=m
        else:a=m
    assert not small(a) and (b==D or small(b))
    return b

def report(root):
    def save(name,rows):
        with (root/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    groups={}
    for row in csv.DictReader((root/'items.csv').open()):
        groups.setdefault(row['mode'],[]).append(row)
    n=1063
    summary,quality,work=[],[],[]
    measures={}
    for tag,rows in groups.items():
        rows.sort(key=lambda r:int(r['item']))
        assert [int(r['item']) for r in rows]==list(range(256,1319))
        for r,b in zip(rows,groups['base'],strict=True):
            assert (r['question_sha256'],r['prompt'])==(b['question_sha256'],b['prompt'])
        def get(k):return np.array([int(r[k]) for r in rows],dtype=np.int64)
        stats={k:get(k) for k in 'stop boxed correct eligible overflow last repeated16 same prompt generated'.split()}
        gap=[int(r['gap']) for r in rows if r['gap']]
        t=stats['prompt']+stats['generated']-1
        assert np.array_equal(get('pairs'),448*t*(t+1)//2)
        local=256 if tag in ('sink128','r20sink') else 0
        b=np.minimum(128,t)
        live=(448-local)*t*(t+1)//2+local*(t*b-b*(b-1)//2)
        cap=np.array([1<<(int(v)-1).bit_length() for v in t])
        assert max(cap)<=1024
        slots=(448-local)*cap**2//2+local*cap*np.minimum(128,cap)
        if local==0:slots+=512*cap//2
        assert np.all(live<=slots)
        costs=dict(inputs=t,generated=stats['generated'],live=live,padded=cap,forest=slots)
        a=int(stats['eligible'].sum())
        measures[tag]=stats,costs
        summary.append(dict(mode=tag,n=n,**{k:int(v.sum()) for k,v in stats.items()},
             max_gap=max(gap,default=''),max_context=int(t.max()),live=int(live.sum()),forest=int(slots.sum()),
             live_per_success=(live.sum()/a if a else ''),slots_per_success=(slots.sum()/a if a else '')))
        for judge in ('correct','eligible','last','stop'):
            if tag=='base':continue
            v=stats[judge]-measures['base'][0][judge]
            gain,loss=int(sum(v>0)),int(sum(v<0))
            lo,hi=interval(n,gain,loss)
            delta=(gain-loss)*100/n
            row=dict(mode=tag,judge=judge,n=n,success=int(stats[judge].sum()),gain=gain,loss=loss,
                       pp=delta,lo=lo,hi=hi,d_upper='',u_lower='',joint_lower='')
            if judge=='eligible':
                d=upper(n,gain+loss,1)
                u=D-upper(gain+loss,loss,49)
                lower=d*min(0,2*u-D)
                row.update(d_upper=d/D,u_lower=u/D,joint_lower=100*lower/D**2)
            for k in (1,3,5):
                row[f'observed_{k}']=int(delta>=-k)
                row[f'screen_{k}']='supported' if lo>=-k else ('below' if hi< -k else 'unresolved')
                row[f'joint_{k}']=int(100*lower>=-k*D**2) if judge=='eligible' else ''
            quality.append(row)
    save('summary',summary)
    if quality:save('quality',quality)
    if len(groups)==1:return
    # Resample on common indices. Convert to floating point before the
    # ratio of sums, which can involve over 10^11 pairs per arm.
    rng=np.random.default_rng(3016)
    def draw(v):
        return np.concatenate([v[ind].sum(1,dtype=np.float64) for ind in batches])
    batches=[rng.integers(0,n,(500,n),dtype=np.int32) for _ in range(60)]
    hits={t:draw(v[0]['eligible']) for t,v in measures.items()}
    for k in measures['base'][1]:
        rep={t:draw(v[1][k]) for t,v in measures.items()}
        for t,(stats,costs) in measures.items():
            for r,(ref,rcosts) in measures.items():
                if t==r:continue
                x,y=float(costs[k].sum()),float(rcosts[k].sum())
                a,b=int(stats['eligible'].sum()),int(ref['eligible'].sum())
                if not (a and b and min(hits[t])>0 and min(hits[r])>0):continue
                ratio=x*b/(y*a)
                values=rep[t]*hits[r]/(rep[r]*hits[t])
                lo,hi=np.percentile(values,[2.5,97.5])
                work.append(dict(mode=t,reference=r,unit=k,total=int(x),success=a,
                       per_success=x/a,ratio=ratio,lo=lo,hi=hi,crossover=1/ratio))
    if work:save('work',work)

if __name__=='__main__':report(Path(sys.argv[1]))

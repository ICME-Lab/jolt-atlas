"""I0438. Price paired f(b) and the exact strip schedule at actual prompt lengths."""
from pathlib import Path
from functools import lru_cache
import csv, sys, statistics
dest=Path(sys.argv[1])
sources=list(map(Path,sys.argv[2:]))
cap=21

def save(name,rs):
    with (dest/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rs[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rs)

def widths(r,c):
    while r and c:
        if r<c:r,c=c,r
        d=1<<(r.bit_length()-1)
        yield d,c
        r-=d

def blocks(m,k):
    assert m%4==0
    while m:
        b=min(k,m.bit_length()-1)
        yield b
        m-=1<<b

def wire(m,k=cap):
    return sum(16*(b*b+4*b+2) for b in blocks(m,k))

def counts(n,k=cap):
    choices=sorted({((n+(1<<b)-1)>>b)<<b for b in range(k+1)})
    return [(s,wire(s,k)) for s in choices]

# Check every legal slack up to the next cap on the small instances.
for m in range(4,2052,4):
    c=counts(m,8)
    for hi in range(m,((m+255)//256)*256+1,4):
        assert min(w for s,w in c if s<=hi)<=wire(hi,8)

@lru_cache(None)
def shape(t,b,local):
    assert 0<=local<=224 and b>0
    a=min(t,b)
    n=(224-local)*t*(t+1)+local*(a*(a+1)+2*(t-a)*a)
    rs=list(widths(t,t+1))*(224-local)
    rs+=list(widths(a,a+1))*local
    rs+=list(widths(t-a,a))*(2*local)
    rs.sort(reverse=True)
    assert sum(d*h for d,h in rs)==n
    sides=sum(d+h for d,h in rs)
    assert sides<=3*((224-local)*(2*t+1)+local*(2*a+1+2*t))
    bits=list(blocks(n,cap))
    assert min(bits)>=2
    left,end,more,cuts=0,0,0,0
    # Avoid iterating over live positions. A full low-axis chunk cannot straddle.
    for d,h in rs:
        assert end%d==0
        while h:
            if not left:left=1<<bits.pop(0)
            assert left%d==0
            use=min(h,left//d)
            left-=use*d
            end+=use*d
            h-=use
            if h:
                cuts+=1
                more+=d
    assert end==n and not bits and not left
    price=counts(n)
    best,best_wire=min((row for row in price if row[0]*100<=101*n),key=lambda p:(p[1],p[0]))
    padded=1<<(t-1).bit_length()
    assert local in (0,128) and padded<=1024
    old=224*padded*padded+256*padded if local==0 else 96*padded*padded+256*padded*min(128,padded)
    oldprice=wire(old)
    return dict(live=n,axis=sides,extra_axis=more,cuts=cuts,strips=len(rs),blocks=len(list(blocks(n,cap))),
                exact_wire=wire(n),one_pct=best,one_pct_wire=best_wire,old=old,old_wire=oldprice)

rows=[]
for directory in sources:
    for r in csv.DictReader((directory/'items.csv').open()):
        tag=r['mode']
        n=int(r['prompt'])+int(r['generated'])-1
        assert int(r['pairs'])==224*n*(n+1)
        short=tag in ('sink128','r20sink')
        s=shape(n,128,128 if short else 0)
        assert s['old']>=s['live']
        rows.append(dict(mode=tag,item=r['item'],m=n,success=int(r.get('eligible',r['correct'])),**s))
save('requests',rows)
summary=[]
for tag in dict.fromkeys(r['mode'] for r in rows):
    sample=[r for r in rows if r['mode']==tag]
    v={k:sum(r[k] for r in sample) for k in rows[0] if k not in ('mode','item')}
    s=dict(mode=tag,n=len(sample),**v,
           median=statistics.median(r['live']/r['old'] for r in sample),
           slot_ratio=v['live']/v['old'],wire_ratio=v['exact_wire']/v['old_wire'],
           one_ratio=v['one_pct']/v['old'],one_wire_ratio=v['one_pct_wire']/v['old_wire'],
           per_success=v['live']/v['success'] if v['success'] else '')
    summary.append(s)
    print(tag,*(round(s[k],5) for k in ('slot_ratio','wire_ratio','one_ratio','one_wire_ratio')),flush=True)
save('summary',summary)
# Separate fixed-length examples for the 1024-position control and awkward lengths.
examples=[]
for n in [127,128,129,256,257,358,512,513,768,1001,1023,1024]:
    for local in (0,128):examples.append(dict(m=n,local=local,**shape(n,128,local)))
save('examples',examples)

"""I0505. Certified high endpoints and the original public row energies."""
import csv,sys,struct,math
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/'research/attention'))
from measure import tensor
root=Path(sys.argv[1])
out=base/'results/energy-guard'
old={(r['case'],int(r['step'])):r for r in csv.DictReader((out.parent/'low-energy/steps.csv').open())}
cost={r['case']:r for r in csv.DictReader((out.parent/'low-energy/costs.csv').open()) if r['b']=='2048'}
def save(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def norm(x):
    s=(x*x).sum(axis=1)
    assert abs(x).max()<=2**23 and s.max()<=2**56
    return s
n=1024
B=65536
limit=2**23-1
P=2**64-59
assert 1024*(2**27-1)**2<P
def charges(h):return np.maximum(0,B*abs(h)-B//2)**2
edges=[]
totals=[]
for case in dict.fromkeys(k[0] for k in old):
    here=root/case if case.startswith('p') else root/'pnext'/case
    p,r=struct.unpack_from('<II',(here/'request').read_bytes())
    t=p+r-1
    data=np.memmap(here/'hints',mode='r',dtype='<i2')
    x=data[:t*n].astype(np.int64).reshape(t,n)
    data=data[t*n:]
    mask=np.zeros((57,t,n),bool)
    public=0
    for i in range(57):
        h=(x+B//2)//B
        lo=x-B*h
        s=norm(x)
        assert abs(h).max()<=127 and -32768<=lo.min() and lo.max()<32768
        ref=old[case,i]
        assert int(ref['nonzero'])==np.count_nonzero(h) and int(ref['energy'])==s.max()
        assert np.array_equal(s,(lo*lo+2*B*h*lo+B*B*h*h).sum(1))
        high_rows=int(np.any(h!=0,axis=1).sum())
        assert int(ref['high_rows'])==high_rows
        public+=high_rows
        rootS=np.fromiter(map(math.isqrt,s),np.int64)
        if i:
            assert abs(h-k).max()<=127 and abs(x-y).max()<=limit
            at=np.flatnonzero(rootS+prior>limit)
            peak=int((rootS+prior).max())
            used=[]
            spent=[]
            full=0
            for u in at:
                a,b=charges(k[u]),charges(h[u])
                order=sorted(np.flatnonzero(a+b),key=lambda j:-int(a[j]+b[j]))
                p0,p1=int(ps[u]),int(s[u])
                for size,j in enumerate(order,1):
                    mask[i-1:i+1,u,j]=True
                    assert a[j]<=y[u,j]**2 and b[j]<=x[u,j]**2
                    p0-=int(a[j])
                    p1-=int(b[j])
                    radius=math.isqrt(p0)+math.isqrt(p1)
                    if radius<=limit:
                        spent.append(radius)
                        used.append(size)
                        break
                else:
                    full+=1
                    used.append(n)
                    mask[i-1:i+1,u]=True
            assert len(used)==len(at)
            edges.append(dict(case=case,step=i,rows=t,initial=peak,over=len(at),one=used.count(1),
                marked=sum(used),max_set=max(used,default=0),fallback=full,after=max(spent,default=0)))
        if i<56:
            for _ in range(5 if i%2==0 else 1):
                w,data,_=tensor(data,t*n)
            k,y,ps,prior=h,x,s,rootS
            x=x+w
    assert len(data)==r*(1 if case=='pmax' else 2)
    ref=cost[case]
    assert int(ref['high_rows'])==public
    hit=int(mask.sum())
    fields=[r for r in edges if r['case']==case]
    oldbits=41*public+16*int(ref['special'])
    assert oldbits==int(ref['extra_bits'])
    info=dict(case=case,t=t,states=mask.size,edges=t*56,over=sum(z['over'] for z in fields),
        one=sum(z['one'] for z in fields),max_set=max(z['max_set'] for z in fields),
        fallback=sum(z['fallback'] for z in fields),unique=hit,rows=int(np.any(mask,axis=2).sum()),
        high_rows=public,prior=int(ref['special']),old_bits=oldbits,bits=16*hit,saved_bits=oldbits-16*hit)
    print(info,flush=True)
    totals.append(info)
save('steps',edges)
save('costs',totals)

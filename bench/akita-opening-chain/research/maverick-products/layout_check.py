"""Audit the actual GGUF slab runs against the pinned tensor dimensions."""
import collections
import numpy as np
from integer_model import Parameters
from source import Store,identity
p=Parameters.read("policy.txt")
assert len(identity())==5
store=Store(p)
totals=collections.Counter()
spans=0
for i,runs in enumerate(store.runs):
    end=0
    for key,start,n,offset in runs:
        assert offset==end and start==totals[key] and offset+n<=store.sizes[i]
        totals[key]+=n
        spans+=1
        end+=n
    assert end==store.sizes[i]
seen=set()
for key,(ne,y,x) in store.shape.items():
    if key=="token_embd.weight":continue
    assert store.ranges[key][2]==totals[key]
    m=store.planes[key]
    assert len(m)==((y+1023)//1024)*ne*(x//1024)
    h=(m[:,2]&65535).astype("i8")
    b=((m[:,2]>>16)&65535).astype("i8")
    assert (m[:,2]>>32==x).all()
    assert ((m[:-1,0]+h[:-1]*4*b[:-1])==m[1:,0]).all()
    assert int(m[-1,0])+h[-1]*4*b[-1]==totals[key]
    r=np.arange(len(m))
    j=r%(x//1024)
    top=r//(x//1024)//ne*1024
    e=r//(x//1024)%ne
    assert (h==np.minimum(y-top,1024)).all()
    for row in [0,h-1]:
        for k in [0,1023]:
            a=m[:,1].astype("i8")+row*x+k
            assert (a//(x*y)==e).all()
            assert (a//x%y==top+row).all()
            assert (a%x==j*1024+k).all()
            assert (m[:,3].astype("i8")+k==store.off[key]+a%x).all()
    for t,(p0,q) in enumerate(store.placed[key]):
        assert (p0,q) not in seen
        seen.add((p0,q))
        assert np.array_equal(store.by_poly[p0,q,1:],m[t,1:])
assert len(seen)==381270 and len(totals)==433
assert max(store.sizes)<2**31
print("tensors",len(totals),"slabs",len(seen),"runs",spans,"bytes",sum(totals.values()))
print("polynomial compressed bytes",min(store.sizes),max(store.sizes))
print("slab corners",4*len(seen),"all passed")

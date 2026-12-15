"""Unpaid native checks on the exact catalog with synthetic signed values."""
import ctypes as ct,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import torch,early as e,inside,reunite as z,h100
from early import r,ONE,ZERO,mul,add,sub,dot,eq,scale
def args(*xs):return [ct.c_void_p(x.ctypes.data) if isinstance(x,np.ndarray) else x for x in xs]
def val(v):return tuple(map(int,v))
def arr(v):return np.array(v,dtype='<u8')
def zeros(n):return np.zeros((n,2),dtype='<u8')
def sample(l,n):return r.elements(b'early/native'+bytes([l]),n)
def permute(a):return (a&7)|((a>>7)&248)|((a<<5)&32512)|(a&~32767)
lib=ct.CDLL(sys.argv[1])
p=h100.Parameters.read('policy.txt')
store=h100.Store(p)
ptx=Path('model.ptx').read_text()
kernels=Path('dense.py').read_text().split('for name in "')[1].split('"')[0].split()
assert ptx.count('.visible .entry')==len(kernels)==52
assert all('.visible .entry '+name+'(' in ptx for name in kernels)
direct,groups=z.layout(store)
map0=inside.slabs()
cross=np.zeros(2,dtype=np.int32)
active=0
for l,layer in enumerate(e.banks):
    assert l==48 or e.rotary(l)==bool(p.layers[l].rp)
    assert l==48 or len(e.bases(l))==e.nf(l)
    for b in layer:
        t=b.slots
        n=b.k//1024
        if b.ne==1:assert [a*1024 for a in t]==direct[b.name,l]
        else:assert b.ne==128 and l%2
        for a in t:
            if a//1024!=(a+n*b.ne-1)//1024:cross[int(b.ne>1)]+=1
        if b.name=='Wur':continue
        for j,a in enumerate(t):
            if b.ne>1 and j:continue
            for x in range(b.ne):
                for y in range(n):
                    dest=a+x*n+y
                    slot,rel,at=map(int,map0[dest])
                    assert slot==l and groups[dest]//8==l and rel==y*b.ne+x
                    active+=1
assert list(cross)==[11,192] and active==52566
print('checked 52 kernels, 277 early inputs, 2694 pieces, physical slabs',active,'crossings',list(map(int,cross)))

rng=np.random.default_rng(253)
# Direct matrix contraction with feature and expert boundaries and short rows.
for n,k,ne,b,t in [(128,5120,1,0,4),(320,5120,1,0,4),(1024,16384,1,0,15),
                   (1024,5120,128,116,4),(1024,8192,128,127,7)]:
    point=sample(n%11+t,30)
    x=eq(point[:10])
    u=eq(point[10:20])
    high=eq(point[20:])
    row=arr(x)
    q=arr(u+high)
    w=np.zeros((ne,n,k),dtype='<i2')
    v=zeros(ne*k)
    i=1023+t*1024
    w[b,:,i]=rng.integers(-4095,4096,n)
    w[b,n-1]=rng.integers(-4095,4096,k)
    lib.choose(b*k+i,0)
    lib.projectA(*args(w,ne,n,k,row,v))
    j=1023+1024*(t*ne+b)
    assert val(v[j])==dot(x[:n],[(int(a)%e.low.P,0) for a in w[b,:,i]])
    out=zeros(1)
    lib.cpuSlice(*args(w[b,n-1],k,ne,b,q,out))
    target=ZERO
    for m,a in enumerate(w[b,n-1]):
        target=add(target,scale(mul(u[m%1024],high[m//1024*ne+b]),int(a)))
    assert val(out[0])==target
    del w
print('native row and column contractions, partial heights 128 and 320, dispatch experts 116 and 127')
# Check all 52 addresses by an independent sum over aligned physical slabs.
query=sample(2,20)
final=sample(1,14)
mix=sample(0,49)
points=[]
amount=[]
qall=[]
coef=[]
for l in range(49):
    t=sample(l,26)
    local=sample(l+51,14)
    q=sample(l+110,e.bits(l))
    tags=e.tags(l,t) if l!=48 else sample(35,198)
    main,wire=e.attrs(l,t[:10],tags,local)
    vals=sample(l+166,e.nf(l))
    out=e.amounts(l,main,vals)
    assert len(out)==e.width[l]
    role=eq(local[10:])
    for b in e.banks[l]:
        for j,k in enumerate(b.indices()):
            w=ONE if b.kind==0 else role[j+8*(b.name=='Wur')]
            assert mul(wire[k],vals[b.family])==mul(w,out[k])
    points.append((local,q))
    amount.append(out)
    qall.append(inside.basis(q))
    coef.extend(e.global_factors(l,final,local,mix[l],out))
found=e.reconstructed(points,final,mix,query,amount)
wq=arr(qall)
amp=arr(coef)
proj=zeros(52<<20)
exp=[ZERO]*52
a=eq(query[:3]+query[8:15])
d=eq(query[3:8]+query[15:])
lo=[dot(a,w[:1024]) for w in qall]
sampled=0
for at,(l,u,x) in enumerate(map0.tolist()):
    if l>=0:
        val0=mul(mul(lo[l],d[at&1023]),mul(qall[l][1024+u],coef[x]))
        exp[at//1024]=add(exp[at//1024],val0)
    if at%431 not in (0,1) and at%1024 not in (0,1023):continue
    for i in [0,7,8,1023]:
        natural=at*1024+i
        lib.choose(natural,0)
        lib.restoreB(*args(map0,wq,amp,len(amp),proj))
        term=ZERO if l<0 else mul(mul(qall[l][i],qall[l][1024+u]),coef[x])
        assert val(proj[permute(natural)])==term
        sampled+=1
assert found==exp
print('overlap reads',len(found),'direct contributions',active,'physical word samples',sampled)
print('local joint rounds and trusted archive side',sum(e.bits(l)+14 for l in range(49)),e.SIDE)

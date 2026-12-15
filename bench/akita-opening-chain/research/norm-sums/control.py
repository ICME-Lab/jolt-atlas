"""I0263. Direct integer and extension checks against the compiled layout."""
from pathlib import Path
import ctypes as ct,math,struct,sys
import numpy as np
import norms as n,gate as g,queries as q
from gate import H,dot,mul,r,total,bt,low,scale,add,sub,ZERO,ONE,eq
if not __debug__:raise RuntimeError('assertions required')
lib=ct.CDLL(sys.argv[1])
ptr=ct.c_void_p
lib.testN.argtypes=[ptr]*5+[ct.c_int]
lib.checkG.argtypes=[ptr]*3
lib.checkG.restype=None
bound=127*(256**5-1)//255
width=5120
def clamp(x):return min(2047,max(-2047,x))
def edge(total):
    v=[]
    while total:
        x=min(bound,math.isqrt(total))
        total-=x*x
        v.append((-1)**len(v)*x)
    return v+[0]*(width-len(v))
rng=np.random.default_rng(263)
xs=[edge(0),edge(1),edge(bound**2),edge((1<<78)-53688)]
xs.extend([[-x for x in row] for row in xs[1:]])
xs.append(([0,1,-1,8191,8192,8193,-8192,-8193,32768,-32768]*512))
xs.extend(rng.integers(-6300000000,6300000001,(16,width)).tolist())
table=np.frombuffer(n.raw,'<i4').reshape(-1,4)
labels=[]
for m in (43,44):
    for row in xs:
        energy=sum(x*x for x in row)
        sigma=math.isqrt(energy+53687)
        rc=((1<<m)+sigma//2)//sigma
        quot=[(x*rc+2**31)//(1<<32) for x in row]
        clipped=list(map(clamp,quot))
        x=np.asarray(row,'<i8')
        ref=np.asarray([rc,*quot,*clipped],'<i8')
        words=np.empty((width,6),'<i2')
        keys=np.empty((width,6),'<i4')
        sums=np.empty(2,'<i8')
        def call():return lib.testN(*(v.ctypes.data for v in (x,ref,words,keys,sums)),width)
        assert call()==-1
        z,b,h,w,p0,p1=words.T.astype('<i8')
        y=b+54073*h-33390077
        assert np.array_equal(z+16384*y,x)
        assert np.array_equal(w*(1<<32)+p0+65536*p1+32768,rc*x)
        assert keys.min()>=0 and keys.max()<107604
        values=table[keys]
        assert np.all(values[:,:,0]==[1,0,2,3,0,0]) and np.array_equal(values[:,:,1],words)
        assert np.array_equal(values[:,3,2],clipped)
        assert not values[:,[0,1,2,4,5],2].any() and not values[:,:,3].any()
        Y,d=map(int,sums)
        assert (Y<<28)+d==energy and Y==sum(int(v)**2 for v in y) and n.reciprocal(Y,d,m)==rc
        labels.append((Y,d))
        ref[1]+=1
        assert call()==0
        ref[1]-=1
        ref[width+1]+=1
        assert call()==0
        x[0]=bound+1
        assert call()==0
print('matched',len(labels),'rows at both exponents, including the exact upper energy and both stream endpoints')
for Y,d in [(0,-1),(1<<52,0),(0,1<<62),(0,-(1<<62)),(1<<50,-53687),(0,low.P),(low.P,0)]:
    try:n.reciprocal(Y,d,43)
    except AssertionError:pass
    else:raise AssertionError((Y,d))
print('rejected wrong quotients, wrong clips, bad stream, negative energy, overflow and prime shifts')
assert all((3,k,k,0) in set0 for set0 in [set(n.rows)] for k in range(-2047,2048))
assert all((2,k,0,k) in set0 for set0 in [set(g.rows)] for k in range(-2047,2048))
assert sum(k==3 and a==b for k,a,b,_ in n.rows)==sum(k==2 and a==c and not b for k,a,b,c in g.rows)==4095
# Compressed entries are independent of the six role weights.
root=H(b'norm test')
tags=n.tags(root)
coeff=np.frombuffer(n.little(tags),'<u8')
out=np.zeros(2,'<u8')
keys=[]
for i in range(n.N):
    lib.checkG(coeff.ctypes.data,table.ctypes.data+16*i,out.ctypes.data)
    v=n.key(tags,i)
    assert v==tuple(map(int,out))
    keys.append(v)
print('matched both sets of 4095 attention fixed points and all',n.N,'table compressions')
rows=b''.join(struct.pack('<Qq',*labels[i%len(labels)]) for i in range(2048))
def overlap(v,y):return dot(eq(v),eq(y))
for run in range(4):
    seed=H(root+bytes([run]))
    point=r.elements(seed+b'p',26)
    st=H(seed+b'rounds')
    u,t=r.elements(st+b'feature',10),r.elements(st+b'time',10)
    c=bt.Terminal(seed,r.elements(seed+b'c',23),point[1],point[2])
    tree=g.Gate(point,point[0],point[3],c)
    arg=n.Norm(tree,rows,run)
    goal,ctrl,terms,rc,rc1=spec=n.weights(st,root,arg)
    assert len(ctrl)==101 and len(terms)==9
    assert total(eq(point[20:25])[:31])==g.active(point)
    assert total(eq(point[20:])[:63])==sub(ONE,mul(sub(ONE,g.active(point)),point[25]))
    assert n.active(point)==ONE
    raw=r.elements(st+b'witness',240)
    v,*rnd=r.elements(st+b'norm mix',27)
    a=r.elements(st+b'norm energy and quotient',44)
    mask=eq(point[20:])
    key=dot(eq(t[:7]),[dot(eq(u),keys[1024*i:1024*(i+1)]) for i in range(128)])
    assert key==dot(tags,n.lookup(tuple(u),tuple(t[:7])))
    kind=[1,0,2,3,0,0]*10+[3]*4
    left=dot(mask,[sub(tree.z,scale(tags[0],k)) for k in kind])
    y,d,r0,y1,d1,r1=n.decode(rows,run)
    sums=dot(a[:4],[dot(eq(a[14:24]),vec) for vec in (y,d,y1,d1)])
    assert goal==total((mul(v,sub(tree.claim,left)),mul(rnd[0],sub(c.value,ONE)),scale(rnd[1],64<<20),sums))
    assert rc==r0 and rc1==r1
    direct=[]
    energy=rounded=ZERO
    for i in range(10):
        j=(143 if i<5 else 13)+3*(i%5)
        z,b,h=raw[j:j+3]
        w,lo,hi=raw[194+3*i:197+3*i]
        clip=raw[(91 if i<5 else 101)+i%5]
        direct.extend(mul(tags[1],value) for value in (z,b,h))
        direct.append(add(mul(tags[1],w),mul(tags[2],clip)))
        direct.extend(mul(tags[1],value) for value in (lo,hi))
        high=total([b,scale(h,54073),scale(ONE,-33390077)])
        x=add(z,scale(high,16384))
        if i>=5:assert x==add(n.word(raw,143+3*(i-5)),q.decoded(raw,7+i-5))
        y2=mul(high,high)
        delta=sub(mul(x,x),scale(y2,1<<28))
        energy=add(energy,dot(a[2*(i//5):2*(i//5)+2],[y2,delta]))
        res=sub(mul(x,dot(eq(t),rc1 if i>=5 else rc)),total([scale(w,1<<32),lo,scale(hi,65536),(32768,0)]))
        rounded=add(rounded,mul(a[4+i],res))
    direct.extend(mul(add(tags[1],tags[2]),x) for x in raw[96:100])
    obs=mul(mul(v,sub(ZERO,dot(mask,direct))),mul(overlap(point[:10],u),overlap(point[10:20],t)))
    carrier=mul(sub(sub(c.z,ONE),key),mul(overlap(c.point[6:16],u),overlap(c.point[16:]+c.point[:3],t)))
    cs=raw[224:228]
    read=mul(mul(carrier,rnd[0]),dot(eq(c.point[3:5]),cs))
    mass=mul(rnd[1],total(scale(mul(x,y),1<<(8*i+h)) for i,x in enumerate(cs) for h,y in enumerate(eq(t[7:]))))
    valid=mul(mul(overlap(rnd[6:16],u),overlap(rnd[16:26],t)),dot(rnd[2:6],[sub(mul(d,d),d) for d in cs]))
    result=n.terminal(root,spec,u,t,raw)
    assert result==total([obs,read,mass,valid,mul(energy,overlap(a[14:24],t)),mul(rounded,mul(overlap(a[24:34],u),overlap(a[34:44],t)))])
    for k in (*range(13,28),*range(91,100),*range(101,106),*range(143,158),*range(194,228)):
        w=raw[:]
        w[k]=add(w[k],ONE)
        assert result!=n.terminal(root,spec,u,t,w)
    gspec=g.weights(st,root,tree)
    w=raw[:]
    w[100]=add(w[100],ONE)
    assert sub(g.terminal(root,gspec,u,t,w),g.terminal(root,gspec,u,t,raw))==mul(gspec[1][-1],mul(overlap(point[:10],u),overlap(point[10:20],t)))
print('four independent field identities with 316 changed readings, both masks and separate reciprocal interpolation')
a=np.arange(24*109*32*2,dtype=np.int64)
expect=a[::2]+17*a[1::2]
def first(x):return x[::2]+17*x[1::2]
m=109*32
temp=first(a[:2*m])
for i,length in [(1,1),(2,2),(4,4),(8,8),(16,8)]:
    assert i+length<=2*i
    a[i*m:(i+length)*m]=first(a[2*i*m:2*(i+length)*m])
a[:m]=temp
assert np.array_equal(a[:24*m],expect)
print('six ordered first-fold panels match an independent full fold')

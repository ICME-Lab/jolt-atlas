"""Independent signed layout, point, count and public column tests for I0262."""
import ctypes as ct,sys
import numpy as np
import gate as g,queries as q
from gate import r,mul,add,sub,scale,eq,total,dot,ONE,ZERO,bt,low,H
p=ct.c_void_p
lib=ct.CDLL(sys.argv[1])
lib.testG.argtypes=[p]
lib.checkG.argtypes=[p,p,p]
lib.checkG.restype=None
raw=np.frombuffer(g.raw,'<i4')
assert lib.testG(raw.ctypes.data)==-1
lib.testK.argtypes=[p,ct.c_int]
for m in (1,2048):assert lib.testK(raw.ctypes.data,m)==-1
print('matched host-compiled device enumeration of 133955584 packed Q/K and 65408 V words')
print('matched all 8388608 host-compiled device encodings against the independently pinned table')
root=H(b'public control')
tag=g.tags(root)
a=np.frombuffer(g.little(tag),'<u8')
b=np.zeros(2,'<u8')
keys=[]
for i in range(g.N):
    lib.checkG(a.ctypes.data,raw.ctypes.data+16*i,b.ctypes.data)
    v=g.key(tag,i)
    assert v==(int(b[0]),int(b[1]))
    keys.append(v)
print('matched all 131072 compressed extension keys including duplicate rows')
def overlap(v,y):return dot(eq(v),eq(y))
def e(n):return r.elements(H(bytes([n])+root),n)
for j in range(4):
    start=H(bytes([j]))
    point=r.elements(start,26)
    z=q.interp(e(2),point[22])
    c=bt.Terminal(start,r.elements(start+b'c',23),point[1],point[2])
    st=H(start+b'test')
    terminal=g.Gate(point,z,point[3],c)
    goal,controls,terms=spec=g.weights(st,root,terminal)
    assert len(controls)==121 and len(terms)==6
    u,t=point[:10],r.elements(st+b'pos',10)
    k=dot(eq(t[:7]),[dot(eq(u),keys[1024*i:1024*(i+1)]) for i in range(128)])
    assert k==dot(tag,g.lookup(tuple(u),tuple(t[:7])))
    w=r.elements(st+b'witness',206)
    v,*rnd=r.elements(st+b'gate mix',27)
    direct=[]
    for i in range(16):
        x,y,h,f,d=w[28+2*i],w[29+2*i],w[106+i],w[158+i],w[60+i]
        assert q.decoded(w,12+i)==sub(add(x,mul(y,add((65536,0),f))),(128,0))
        direct.append(dot(tag,[ZERO,x,y,h]))
    direct.extend(mul(tag[1],b0) for b0 in w[158:174]+w[60:76])
    for i in range(7):
        x,y,h,f=w[2*i],w[2*i+1 if i<6 else 178],w[179+i],w[186+i]
        assert q.decoded(w,i)==add(scale(x,2048 if i<6 else 1),f)
        direct.append(dot(tag,[ZERO,x,y,h]))
    for i in range(7):
        direct.append(dot(tag,[ZERO,w[186+i],w[2*i+1 if i<6 else 178],ZERO]))
    mask=eq(point[20:])
    left=dot(mask,[sub(z,tag[0])]*16+[z]*32+[sub(z,scale(tag[0],2))]*7+[sub(z,scale(tag[0],3))]*6+[sub(z,scale(tag[0],4)),ONE,ONE])
    assert goal==total((mul(v,sub(terminal.claim,left)),mul(rnd[0],sub(c.value,ONE)),scale(rnd[1],g.MASS)))
    obs=mul(mul(v,sub(ZERO,dot(mask[:62],direct))),mul(overlap(point[:10],u),overlap(point[10:20],t)))
    carrier=mul(sub(sub(c.z,ONE),k),mul(overlap(c.point[6:16],u),overlap(c.point[16:]+c.point[:3],t)))
    cs=w[174:178]
    read=mul(mul(carrier,rnd[0]),dot(eq(c.point[3:5]),cs))
    mass=mul(rnd[1],total(scale(mul(x,y),1<<(8*i+h)) for i,x in enumerate(cs) for h,y in enumerate(eq(t[7:]))))
    valid=mul(mul(overlap(rnd[6:16],u),overlap(rnd[16:26],t)),dot(rnd[2:6],[sub(mul(d,d),d) for d in cs]))
    check=g.terminal(root,spec,u,t,w)
    assert check==total([obs,read,mass,valid])
    for i in [*range(13),*range(28,76),*range(106,122),*range(158,193)]:
        ww=w[:]
        ww[i]=add(w[i],ONE)
        assert check!=g.terminal(root,spec,u,t,ww)
    assert total(mask[:16])==mul(sub(ONE,point[24]),sub(ONE,point[25]))
    assert total(mask[:48])==sub(ONE,mul(point[24],point[25]))
    assert total(eq(point[20:25])[:30])==g.active(point)
    assert total(mask[:62])==sub(ONE,mul(sub(ONE,g.active(point)),point[25]))
    logical=eq([point[25]]+point[20:25])
    assert all(logical[i]==mask[(i>>1)+(i%2)*32] for i in range(64))
print('four independent off-cube identities, 448 changed QKV, gate and count reads, 64 roles and active pair correction')

positions={x for x in g.rows}
def admitted(gw,s,u,a,b,t):
    return (1,a,b,s) in positions and (0,t,0,0) in positions and (0,u,0,0) in positions and gw+128==a+b*(65536+t)
for sgn in (0,1):
    for i in (65408,65409,82048,98687,98688,98689,98900-1):
        flag,a,b,s=g.rows[i]
        t,u=(-32768,32639) if sgn else (32639,-32768)
        gw=a+b*(65536+t)-128
        assert admitted(gw,s,u,a,b,t)
        assert not admitted(gw,s+1,u,a,b,t)
        assert not admitted(gw,s,u,a+1,b,t)
        assert not admitted(gw,s,u,a,b+1,t)
        for x in (-32769,32640,32767):
            assert not admitted(gw,s,x,a,b,t)
            assert not admitted(a+b*(65536+x)-128,s,u,a,b,x)
        if b:assert not admitted(gw,s,t,a,b,u)
        assert g.key(tag,i)!=g.key(tag,32768+u)
print('14 explicit boundary witnesses, wrong typed roles, altered signed triples and forbidden scalar endpoints')

for m,kind in [(2048,3),(1,4)]:
    def check(a,j,c,r,kind0=kind):
        return (2,a,j,c) in positions and (kind0,r,j,0) in positions
    for a in (-32768,-2052,-2048,-2047,-1,0,1,2047,2048,32636):
        j=int(a< -2048 or a>=2048)
        c=min(2047,max(-2047,a))
        k=m*(1+3*j)
        for r0 in (0,k-1):
            assert check(a,j,c,r0) and not check(a,1-j,c,r0) and not check(a,j,c+1,r0)
            assert min(2047,max(-2047,(a*m+r0)//m))==c
        assert not check(a,j,c,k) and not check(a,j,c,-1)
        assert not check(a,j,c,0,1)
    assert not check(0,0,0,m) and (kind,m,1,0) in positions
assert (4,1,0,0) not in positions and (3,1,0,0) in positions
print('rejected orphan residuals, wrong width and clipped values, gate role confusion and an out-of-range V remainder')

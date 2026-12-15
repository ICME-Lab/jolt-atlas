"""Independent signed layout, point, count and public column tests for I0261."""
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
    assert len(controls)==93 and len(terms)==6
    u,t=point[:10],r.elements(st+b'pos',10)
    k=dot(eq(t[:7]),[dot(eq(u),keys[1024*i:1024*(i+1)]) for i in range(128)])
    assert k==dot(tag,g.lookup(tuple(u),tuple(t[:7])))
    w=r.elements(st+b'witness',190)
    v,*rnd=r.elements(st+b'gate mix',27)
    direct=[]
    for i in range(16):
        x,y,h,f,d=w[28+2*i],w[29+2*i],w[106+i],w[158+i],w[60+i]
        assert q.decoded(w,12+i)==sub(add(x,mul(y,add((65536,0),f))),(128,0))
        direct.append(dot(tag,[ZERO,x,y,h]))
    direct.extend(mul(tag[1],b0) for b0 in w[158:174]+w[60:76])
    mask=eq(point[20:])
    left=dot(mask,[sub(z,tag[0])]*16+[z]*32+[ONE]*16)
    assert goal==total((mul(v,sub(terminal.claim,left)),mul(rnd[0],sub(c.value,ONE)),scale(rnd[1],g.MASS)))
    obs=mul(mul(v,sub(ZERO,dot(mask[:48],direct))),mul(overlap(point[:10],u),overlap(point[10:20],t)))
    carrier=mul(sub(sub(c.z,ONE),k),mul(overlap(c.point[6:16],u),overlap(c.point[16:]+c.point[:3],t)))
    cs=w[174:178]
    read=mul(mul(carrier,rnd[0]),dot(eq(c.point[3:5]),cs))
    mass=mul(rnd[1],total(scale(mul(x,y),1<<(8*i+h)) for i,x in enumerate(cs) for h,y in enumerate(eq(t[7:]))))
    valid=mul(mul(overlap(rnd[6:16],u),overlap(rnd[16:26],t)),dot(rnd[2:6],[sub(mul(d,d),d) for d in cs]))
    check=g.terminal(root,spec,u,t,w)
    assert check==total([obs,read,mass,valid])
    for i in [*range(28,76),*range(106,122),*range(158,178)]:
        ww=w[:]
        ww[i]=add(w[i],ONE)
        assert check!=g.terminal(root,spec,u,t,ww)
    assert total(mask[:16])==mul(sub(ONE,point[24]),sub(ONE,point[25]))
    assert total(mask[:48])==sub(ONE,mul(point[24],point[25]))
    logical=eq([point[25]]+point[20:25])
    assert all(logical[i]==mask[(i>>1)+(i%2)*32] for i in range(64))
print('four independent off-cube identities, 336 changed gate and count reads, 64 roles and active pair correction')

positions={x for x in g.rows}
def admitted(gw,s,u,a,b,t):
    return (1,a,b,s) in positions and (0,t,0,0) in positions and (0,u,0,0) in positions and gw+128==a+b*(65536+t)
for sgn in (0,1):
    for i in (65408,65409,97920,130431,130432,130433,130644-1):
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

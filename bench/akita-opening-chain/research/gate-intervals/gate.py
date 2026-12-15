"""I0261. Public gate relation, compressed keys, two sumchecks and point equations."""
import functools,hashlib,math,struct
from typing import NamedTuple
from early import r,low,ONE,ZERO,eq,dot,little,read,H,add,sub,mul,scale
import binary as bt
if not __debug__:raise RuntimeError('assertions required')
MASS=48<<20
N=1<<17
SIZE=low.total(20)-16+bt.SIZE
DIGEST=bytes.fromhex('ec0a7f305ac15df307c94039df8f42c4fd53bad0df5e3c5c0802fc0e24dd9b8b')
def silu(x):
    x=max(-16384,min(16383,x))/256.
    v=64.*x/(1.+math.exp(-x))
    return min(4095,max(-4095,(1 if v>=0 else -1)*math.floor(abs(v)+.5)))
TS=[silu(i) for i in range(-32768,32768)]
assert hashlib.sha256(struct.pack('<65536h',*TS)).hexdigest()=='66da37f871fda9e76d3e675d8e967fc02a3959c007f3705ffa1fb725d4a87e6f'
rows=[(0,u,0,0) for u in range(-32768,32640)]
rows.extend((1,a,0,TS[a+32640]) for a in range(-32512,32512))
for b in (1,2,4,8,16,32,43):
    start=-256 if b<43 else -27264
    rows.extend((1,a,b,4095) for a in range(start,start+b))
    rows.extend((1,-1-a,-b,0) for a in range(start,start+b))
assert len(rows)==130644
rows+=[rows[0]]*(N-len(rows))
raw=b''.join(struct.pack('<4i',*v) for v in rows)
assert hashlib.sha256(raw).digest()==DIGEST
def scope(root):return H(b'I0261/gate'+DIGEST+root)
def tags(root):return r.elements(scope(root)+b'tag',4)
def begin(root,s):
    seed=H(scope(root)+bytes([s]))
    return seed,r.elements(seed,2)
def total(seq):
    u=ZERO
    for y in seq:u=add(u,y)
    return u
def key(coeff,i):return total(scale(a,b) for a,b in zip(coeff,rows[i],strict=True) if b)
class Gate(NamedTuple):
    p:list
    z:tuple
    claim:tuple
    c:bt.Terminal
def link(cap,g):
    return H(b'gate result'+cap+g.c.state+little([g.c.value,g.claim]))
def verify(root,s,packet):
    assert len(packet)==SIZE
    st,poles=begin(root,s)
    ct=packet[-bt.SIZE:]
    claim=read(packet[:16])[0]
    a,b=bt.roots(ct)
    st,v=low.nextcoin(st,little([a,b]))
    value=low.line(a,b,v)
    pt=[v]
    off=16
    for level in range(26):
        bottom=level==25
        if bottom:
            last=pt.pop()
            z=low.line(a,b,last)
            active=sub(ONE,pt[24])
            amount=mul(mul(last,sub(ONE,last)),mul(sub(b,a),sub(b,a)))
            value=sub(value,mul(active,amount))
        assert len(pt)==level+int(not bottom)
        p=[]
        for u in pt:
            msg=packet[off:off+32]
            off+=32
            w,k=read(msg)
            if u==ZERO:lo,hi=value,w
            else:lo,hi=w,mul(sub(value,mul(w,sub(ONE,u))),low.inv(u))
            st,t=low.nextcoin(st,msg)
            value=low.poly(lo,hi,k,t)
            p.append(t)
        msg=packet[off:off+32]
        off+=32
        x,y=read(msg)
        assert value==mul(x,y),('gate level',level)
        st,t=low.nextcoin(st,msg)
        value=low.line(x,y,t)
        pt=p+[t] if bottom else p[:-1]+[t,p[-1]]
    assert off==len(packet)-bt.SIZE and value==claim and len(pt)==26
    return Gate(pt,z,claim,bt.verify(st,poles,ct))
def weights(st,root,g):
    a=eq(g.p[20:26])
    tag,A,B,S=tags(root)
    v,*rnd=r.elements(st+b'gate mix',27)
    k=sub(g.claim,add(mul(total(a[:48]),g.z),total(a[48:])))
    goal=mul(v,add(k,mul(total(a[:16]),tag)))
    c=g.c
    goal=add(goal,add(mul(rnd[0],sub(c.value,ONE)),scale(rnd[1],MASS)))
    ctrl=[]
    for i in range(16):
        ctrl.extend(scale(mul(v,mul(x,y)),-1) for x,y in
            [(a[i],A),(a[i],B),(a[i],S),(a[16+i],A),(a[32+i],A)])
    _,count=bt.factors(0,c,rnd)
    return goal,ctrl+count,[g.p[:10],g.p[10:20],*bt.public(c,rnd)]
@functools.lru_cache(maxsize=96)
def lookup(u,t):
    # Evaluate the four public integer columns first. Only their tags depend on the layer.
    f,y=eq(u),eq(t)
    assert len(f)==1024 and len(y)==128
    result=[]
    for col in range(4):
        tmp=[]
        for j in range(128):
            a=b=0
            for i,(x0,x1) in enumerate(f):
                z=rows[1024*j+i][col]
                if z:a+=x0*z;b+=x1*z
            tmp.append((a%low.P,b%low.P))
        result.append(dot(y,tmp))
    return result
def terminal(root,weights,u,t,w):
    _,a,(p,q,x,y,b,d)=weights
    folded=[v for i in range(16) for v in (w[28+2*i],w[29+2*i],w[106+i],w[158+i],w[60+i])]
    z=mul(mul(bt.overlap(p,u),bt.overlap(q,t)),dot(a[:80],folded))
    c=w[174:178]
    k=dot(tags(root),lookup(tuple(u),tuple(t[:7])))
    read0=mul(mul(bt.overlap(x,u),bt.overlap(y,t)),sub(a[80],k))
    mass=dot(eq(t[7:]),[(1<<i,0) for i in range(8)])
    bit=mul(bt.overlap(b,u),bt.overlap(d,t))
    return total([z,mul(read0,dot(a[81:85],c)),mul(mass,dot(a[85:89],c)),
                  mul(bit,dot(a[89:93],[mul(v,sub(v,ONE)) for v in c]))])

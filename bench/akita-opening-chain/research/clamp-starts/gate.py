"""I0262. Public gate and QKV relations, compressed keys, two sumchecks and point equations."""
import functools,hashlib,math,struct
from typing import NamedTuple
from early import r,low,ONE,ZERO,eq,dot,little,read,H,add,sub,mul,scale
import binary as bt
if not __debug__:raise RuntimeError('assertions required')
MASS=62<<20
N=1<<17
SIZE=low.total(20)-16+bt.SIZE
DIGEST=bytes.fromhex('7e554a7d4916418f03e41085dd2ddd8d7b30f514c4b9c4d46ac8fcce36984b43')
def silu(x):
    x=max(-16384,min(16383,x))/256.
    v=64.*x/(1.+math.exp(-x))
    return min(4095,max(-4095,(1 if v>=0 else -1)*math.floor(abs(v)+.5)))
TS=[silu(i) for i in range(-32768,32768)]
assert hashlib.sha256(struct.pack('<65536h',*TS)).hexdigest()=='66da37f871fda9e76d3e675d8e967fc02a3959c007f3705ffa1fb725d4a87e6f'
rows=[(0,u,0,0) for u in range(-32768,32640)]
rows.extend((1,a,0,TS[a+32640]) for a in range(-16640,16640))
for b in (1,2,4,8,16,32,43):
    start=-16128 if b==1 else -256 if b<43 else -27264
    rows.extend((1,a,b,4095) for a in range(start,start+b))
    rows.extend((1,-1-a,-b,0) for a in range(start,start+b))
assert len(rows)==98900
for a in range(-32768,32640):
    j=int(not -2048<=a<2048)
    if j==0 or not a%4:rows.append((2,a,j,min(2047,max(-2047,a))))
for kind,m in ((3,2048),(4,1)):
    for j in range(2):rows.extend((kind,x,j,0) for x in range(m*(1+3*j)))
assert len(rows)==128569
rows+=[rows[0]]*(N-len(rows))
raw=b''.join(struct.pack('<4i',*v) for v in rows)
assert hashlib.sha256(raw).digest()==DIGEST
def scope(root):return H(b'I0262/gate'+DIGEST+root)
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
def active(p):return sub(ONE,mul(mul(p[21],p[22]),mul(p[23],p[24])))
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
            a,b=poles
            last=pt.pop()
            z=low.line(a,b,last)
            mask=active(pt)
            amount=mul(mul(last,sub(ONE,last)),mul(sub(b,a),sub(b,a)))
            value=sub(value,mul(mask,amount))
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
    k=sub(g.claim,add(mul(total(a[:62]),g.z),total(a[62:])))
    kind=total((total(a[:16]),scale(total(a[48:55]),2),scale(total(a[55:61]),3),scale(a[61],4)))
    goal=mul(v,add(k,mul(kind,tag)))
    c=g.c
    goal=add(goal,add(mul(rnd[0],sub(c.value,ONE)),scale(rnd[1],MASS)))
    ctrl=[]
    for i in range(16):
        ctrl.extend(scale(mul(v,mul(x,y)),-1) for x,y in
            [(a[i],A),(a[i],B),(a[i],S),(a[16+i],A),(a[32+i],A)])
    _,count=bt.factors(0,c,rnd)
    ctrl+=count
    for i in range(7):
        x,y=a[48+i],a[55+i]
        ctrl.extend(scale(mul(v,mul(z,c0)),-1) for z,c0 in [(x,A),(add(x,y),B),(x,S),(y,A)])
    return goal,ctrl,[g.p[:10],g.p[10:20],*bt.public(c,rnd)]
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
    extra=[v for i in range(7) for v in (w[2*i],w[2*i+1 if i<6 else 178],w[179+i],w[186+i])]
    z=add(z,mul(mul(bt.overlap(p,u),bt.overlap(q,t)),dot(a[93:],extra)))
    c=w[174:178]
    k=dot(tags(root),lookup(tuple(u),tuple(t[:7])))
    read0=mul(mul(bt.overlap(x,u),bt.overlap(y,t)),sub(a[80],k))
    mass=dot(eq(t[7:]),[(1<<i,0) for i in range(8)])
    bit=mul(bt.overlap(b,u),bt.overlap(d,t))
    return total([z,mul(read0,dot(a[81:85],c)),mul(mass,dot(a[85:89],c)),
                  mul(bit,dot(a[89:93],[mul(v,sub(v,ONE)) for v in c]))])

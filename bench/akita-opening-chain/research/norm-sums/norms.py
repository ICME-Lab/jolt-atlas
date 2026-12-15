"""I0263. Public signed norm table, two-sum decoder and terminal equations."""
import functools,hashlib,math,struct
from typing import NamedTuple
from early import r,low,ONE,ZERO,eq,dot,little,read,H,add,sub,mul,scale
import binary as bt,gate as gt
from gate import N,SIZE,total,Gate
if not __debug__:raise RuntimeError('assertions required')
MASS=64<<20
LABELS=2048*16
DIGEST=bytes.fromhex('cab62d52a8ad75e35a9a7514fd600858ba5dccfef7eab45234cec8b4c32009f6')
rows=[(0,i,0,0) for i in range(-32768,32768)]
rows.extend((1,i,0,0) for i in range(-16255,16256))
rows.extend((2,i,0,0) for i in range(1236))
rows.extend((3,i,max(-2047,min(2047,i)),0) for i in range(-4160,4161))
assert len(rows)==107604
rows+=[rows[0]]*(N-len(rows))
raw=b''.join(struct.pack('<4i',*v) for v in rows)
assert hashlib.sha256(raw).digest()==DIGEST
def scope(root):return H(b'I0263/norm'+DIGEST+root)
def tags(root):return r.elements(scope(root)+b'tag',4)
def begin(root,s):
    seed=H(scope(root)+bytes([s]))
    return seed,r.elements(seed,2)
def active(p):return ONE
def verify(root,s,packet):return gt.verify(root,s,packet,begin,active)
def key(coeff,i):return total(scale(a,b) for a,b in zip(coeff,rows[i],strict=True) if b)
class Norm(NamedTuple):
    tree:Gate
    labels:bytes
    layer:int
def link(cap,n):
    return H(b'norm result'+gt.link(cap,n.tree)+n.labels)
def high(w,i):return sub(add(w[i+1],scale(w[i+2],54073)),(33390077,0))
def word(w,i):return add(w[i],scale(high(w,i),16384))
def reciprocal(y,d,m):
    assert 0<=y<1<<52 and abs(d)<1<<62
    energy=(y<<28)+d
    assert 0<=energy and energy+53687<1<<78
    sigma=math.isqrt(energy+53687)
    return ((1<<m)+(sigma>>1))//sigma
def decode(labels,l):
    assert 0<=l<48 and len(labels)==LABELS
    v=[(y,d,reciprocal(y,d,44 if l==0 and k<1024 else 43)) for k,(y,d) in enumerate(struct.iter_unpack('<Qq',labels))]
    return [[(x%low.P,0) for x in q] for i in (0,1024) for q in zip(*v[i:i+1024])]
def pos(i):return (143 if i<5 else 13)+3*(i%5)
def clipped(i):return (91 if i<5 else 101)+i%5
def weights(st,root,n):
    g=n.tree
    a=eq(g.p[20:26])
    tag,A,C,_=tags(root)
    v,*rnd=r.elements(st+b'norm mix',27)
    kind=total(scale(x,[1,0,2,3,0,0][i%6] if i<60 else 3) for i,x in enumerate(a))
    goal=mul(v,add(sub(g.claim,g.z),mul(kind,tag)))
    c=g.c
    goal=add(goal,add(mul(rnd[0],sub(c.value,ONE)),scale(rnd[1],MASS)))
    ctrl=[]
    for i in range(10):
        for j,z in [(0,A),(1,A),(2,A),(3,A),(3,C),(4,A),(5,A)]:
            ctrl.append(scale(mul(v,mul(a[6*i+j],z)),-1))
    ctrl+=[scale(mul(v,mul(x,add(A,C))),-1) for x in a[60:]]
    _,count=bt.factors(0,c,rnd)
    ctrl+=count
    k=r.elements(st+b'norm energy and quotient',44)
    ctrl+=k[:14]
    y,d,rc,y1,d1,rc1=decode(n.labels,n.layer)
    t=eq(k[14:24])
    goal=add(goal,dot(k[:4],[dot(t,q) for q in (y,d,y1,d1)]))
    return goal,ctrl,[g.p[:10],g.p[10:20],*bt.public(c,rnd),k[14:24],k[24:34],k[34:44]],rc,rc1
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
    _,a,(p,q,x,y,b,d,te,f,tr),rc,rc1=weights
    coefficients=[dot(eq(t),row) for row in (rc,rc1)]
    folded=[]
    energy=ZERO
    rounded=ZERO
    for i in range(10):
        j=pos(i)
        z,h=w[j],high(w,j)
        k=194+3*i
        g,r0,r1=w[k:k+3]
        folded.extend((*w[j:j+3],g,w[clipped(i)],r0,r1))
        e0,e1=a[87+2*(i//5):89+2*(i//5)]
        energy=add(energy,add(mul(e0,mul(h,h)),mul(e1,mul(z,add(z,scale(h,32768))))))
        den=total([scale(g,1<<32),r0,scale(r1,65536),(32768,0)])
        rounded=add(rounded,mul(a[91+i],sub(mul(word(w,j),coefficients[i//5]),den)))
    folded.extend(w[96:100])
    z=mul(mul(bt.overlap(p,u),bt.overlap(q,t)),dot(a[:74],folded))
    c=w[224:228]
    k=dot(tags(root),lookup(tuple(u),tuple(t[:7])))
    read0=mul(mul(bt.overlap(x,u),bt.overlap(y,t)),sub(a[74],k))
    mass=dot(eq(t[7:]),[(1<<i,0) for i in range(8)])
    bit=mul(bt.overlap(b,u),bt.overlap(d,t))
    return total([z,mul(read0,dot(a[75:79],c)),mul(mass,dot(a[79:83],c)),
        mul(bit,dot(a[83:87],[mul(v,sub(v,ONE)) for v in c])),
        mul(bt.overlap(te,t),energy),mul(mul(bt.overlap(f,u),bt.overlap(tr,t)),rounded)])

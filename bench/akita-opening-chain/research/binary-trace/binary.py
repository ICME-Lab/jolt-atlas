"""I0256. Binary table statement and CPU reader for one layer of one slot."""
from typing import NamedTuple
from early import r,low,ONE,ZERO,eq,dot,little,read,H,add,sub,mul,scale
if not __debug__:raise RuntimeError('assertions required')
SIZE=1024+32*sum(n+1 for n in range(6,23))
assert SIZE==9184
class Terminal(NamedTuple):
    state:bytes
    point:list
    z:tuple
    value:tuple

def roots(raw):
    terms=read(raw[:1024])
    assert len(terms)==64
    def power(v):
        a=ONE
        for x in reversed(v):a=mul(x,mul(a,a))
        return a
    return power(terms[:32]),power(terms[32:])

def join(st,raw):
    assert len(raw)==1024
    seed=H(b'I0256/roots'+st+raw)
    point=r.elements(seed,6)
    return seed,point,dot(eq(point),read(raw))
def end(st,old,poles,value):
    assert len(old)==23
    return Terminal(st,old,low.line(*poles,old[5]),value)
def verify(st,poles,tape):
    assert len(tape)==SIZE
    st,old,value=join(st,tape[:1024])
    at=1024
    for n in range(6,23):
        assert len(old)==n
        point=[]
        for x in old:
            raw=tape[at:at+32]
            at+=32
            a,b=read(raw)
            u=sub(ONE,x)
            if x==ZERO:lo,hi=value,a
            else:lo,hi=a,mul(sub(value,mul(u,a)),low.inv(x))
            st,t=low.nextcoin(st,raw)
            point.append(t)
            value=low.poly(lo,hi,b,t)
        raw=tape[at:at+32]
        at+=32
        a,b=read(raw)
        assert mul(a,b)==value,('table level',n)
        st,t=low.nextcoin(st,raw)
        value=low.line(a,b,t)
        old=point+[t]
    assert at==len(tape)
    return end(st,old,poles,value)

def link(cap,c):
    return H(b'I0256/leaf'+cap+c.state+little([c.value]))
def toss(st):return r.elements(st+b'count constraints',26)
def public(c,rnd):
    p=c.point
    return p[6:16],p[16:]+p[:3],rnd[6:16],rnd[16:26]
def factors(l,c,rnd):
    target=add(mul(rnd[0],sub(c.value,ONE)),scale(rnd[1],low.mass(l)))
    ctrl=[sub(c.z,ONE)]+[mul(rnd[0],x) for x in eq(c.point[3:5])]
    return target,ctrl+[scale(rnd[1],1<<(8*p)) for p in range(4)]+rnd[2:6]

def moments(x,y,weights):
    # Sum products of equality weights and their first moments. No divisions.
    a,b=ONE,ZERO
    for u,v,d in zip(x,y,weights,strict=True):
        h=mul(u,v)
        w=add(mul(sub(ONE,u),sub(ONE,v)),h)
        b=add(mul(b,w),scale(mul(a,h),d))
        a=mul(a,w)
    return a,b
def overlap(x,y):return moments(x,y,[0]*len(x))[0]
def terminal(c,rnd,u,t,coeff,vals):
    x,y,b,d=public(c,rnd)
    f,fi=moments(x,u,[1<<i for i in range(10)])
    g,gi=moments(y,t,[1<<i for i in range(7)]+[0]*3)
    factor=sub(mul(sub(mul(coeff[0],f),fi),g),scale(mul(f,gi),1024))
    bit=mul(overlap(b,u),overlap(d,t))
    total=dot(eq(t[7:]),[(1<<i,0) for i in range(8)])
    assert len(vals)==4
    left=mul(factor,dot(coeff[1:5],vals))
    right=mul(total,dot(coeff[5:9],vals))
    test=mul(bit,dot(coeff[9:],[mul(v,sub(v,ONE)) for v in vals]))
    return add(add(left,right),test)

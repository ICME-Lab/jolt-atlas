"""Independent arithmetic and address controls before using the GPU worker."""
import ctypes as ct,hashlib,math,struct,sys
from pathlib import Path
import queries as q,state as sw
from queries import ZERO,ONE,r,scale,dot,mul,eq,add,sub
lib=ct.CDLL(sys.argv[1])
lib.positionW.restype=ct.c_uint64
lib.encodeW.argtypes=[ct.c_int64,ct.c_void_p]
lib.encodeW.restype=ct.c_bool
def bad(fn,*args):
    try:fn(*args)
    except (AssertionError,struct.error):return
    raise AssertionError('accepted invalid input')
def elt(x):return (x%sw.P,0)
def flip(x):return bytes([x[0]^1])+x[1:]
def random(s,n):return r.elements(s.encode(),n)
def raw(x):return struct.pack('<5120q',*x)
def check_norm(x):
    a=sw.final(raw(x))
    energy=sum(v*v for v in x)+53687
    lo,hi=0,1<<39
    while hi-lo>1:
        mid=(hi+lo)//2
        if mid*mid<=energy:lo=mid
        else:hi=mid
    inv=(2**44+lo)//(2*lo)
    calculated=[max(-2047,min(2047,(2*t*inv+2**32)//2**33)) for t in x]
    assert a==calculated
    p=random('head',13)
    value=dot(eq(p),list(map(elt,a))+[ZERO]*3072)
    sw.head(raw(x),p,value)
    bad(sw.head,raw(x),p,add(value,ONE))
xmax=127*(256**5-1)//255
for x in [[0]*5120,[-xmax]+[0]*5119,[xmax]+[0]*5119,
          [(-1)**k*(k*1245659+659) for k in range(5120)],[(1<<32)+11]*5120]:
    check_norm(x)
for a in [[xmax+1]+[0]*5119,[-xmax-1]+[0]*5119,[1<<33]*5120]:
    bad(sw.final,raw(a))
u=raw([0]*5120)
v=raw([100000]+[0]*5119)
assert sw.final(v)==sw.final(raw([100001]+[0]*5119)) and sw.bind(b'a',v)!=sw.bind(b'a',raw([100001]+[0]*5119))
bad(sw.final,u[:-1])
print('final RMS norm: five exact energies including a >64-bit case, two overflow directions, squared bound, head padding and changed row')
ids=Path('requests.bin').read_bytes()
digests=bytes.fromhex(Path(sys.argv[2]).read_text())
tests=[]
for s in range(24):
    chunk=ids[4096*s:4096*(s+1)]
    tokens=sw.request(s,chunk,digests)
    bad(sw.request,s,flip(chunk),digests)
    bad(sw.request,s,chunk,flip(digests))
    tests.append(tokens)
assert len(set(tests[0]))<1024
tests.extend([(0,)*1024,tuple(([0,1,16383,16384,sw.V-1,sw.V-1,10,20])*128)])
for k,tokens in enumerate(tests):
    p=random('token'+str(k),18)
    t=random('time'+str(k),10)
    levels=sw.aggregated(tokens,t)
    z=ZERO
    for word,value in levels.items():
        a=ONE
        for i,b in enumerate(p):a=mul(a,b if word>>i&1 else sub(ONE,b))
        z=add(z,mul(a,value))
    assert z==sw.token_eval(tokens,t,p)
    assert dot(list(levels.values()),[ONE]*len(levels))==ONE
    assert any(levels[token]!=weight for token,weight in zip(tokens,eq(t)))
print('26 multiplicity contractions including 24 pinned requests, all repeats, final token, missing mass and 48 digest rejections')
for k in range(16):
    for index in (0,1,16383):
        for g in range(5):
            a=lib.positionW(16384*k+index,g)
            assert a==((10*k+2*g)*16384+index)*1024
            assert 0<=a and a+(1<<24)+1023<160*(1<<24)
for v0 in (0,16383,16384,sw.V-1,sw.V,(1<<18)-1):
    p=[elt(v0>>j&1) for j in range(18)]
    b=random('blocks',5)
    words=[ZERO]*237
    desc=[]
    for i in range(80):
        value=([-2147483648,-65537,-1,0,2147483647][i%5] if ((i//5)<<14)+(v0&16383)<sw.V else 0)
        words[2*i]=elt((value&65535)-32768)
        words[2*i+1]=elt(value>>16)
        desc.append(elt(value))
    ref=dot(b,desc[(v0>>14)*5:(v0>>14)*5+5])
    assert sw.combine(b,p,words)==ref
    j0=(v0>>14)*10
    words[j0]=add(words[j0],ONE)
    assert sw.combine(b,p,words)!=ref
print('240 host bucket offsets and six vocabulary boundaries with signed low digit centering and zero extension')
def limbs(v):
    a=(ct.c_int16*3)()
    assert lib.encodeW(v,a)
    assert (a[2]<<32)+((a[1]+32768)<<16)+a[0]+32768==v
    return list(map(elt,a))
for x in [-2**47,-2**39,-65537,-1,0,1,65535,65536,2**39,2**47-1]:limbs(x)
for x in [-2**47-1,2**47]:assert not lib.encodeW(x,(ct.c_int16*3)())
base=r.hash256(b'state')
reg={k:bytes([k])*256 for k in range(48)}
pin=sw.pin(b'b'*256)
for k in range(48):
    spec=sw.boundary(base,reg,pin,k)
    assert spec!=sw.boundary(base,reg|{k:b'v'*256},pin,k)
    if k:assert spec!=sw.boundary(base,reg|{k-1:reg[k],k:reg[k-1]},pin,k)
    else:assert spec!=sw.boundary(base,reg,flip(pin),k)
    row=sw.edge(spec,ONE)
    nextrow=sw.edge(r.hash256(spec),ZERO)
    pair=(row,nextrow)
    seed=sw.link(base,pair)
    assert seed!=sw.link(base,(row._replace(value=ZERO),nextrow))
    assert seed!=sw.link(base,(row,nextrow._replace(value=ONE)))
    a=random('u'+str(k),10)
    t=random('t'+str(k),10)
    x=[(-1)**(i+k)*(i+1)*(k+1)*123321 for i in range(5)]
    o=[(i-2)*7654321 for i in range(5)]
    d=[(k-18)*125541+i for i in range(5)]
    w=[ZERO]*170
    for j,v0 in ((143,x),(13,o),(76,d)):w[j:j+15]=sum(map(limbs,v0),[])
    goal,c,vec=sw.weights(seed,pair)
    al=r.elements(seed+b'state',2)
    assert goal==al[0] and len(c)==10 and len(vec)==4096
    z=ZERO
    for i,(coeff,point,y) in enumerate(zip(al,pair,[x,[x[j]+o[j]+d[j] for j in range(5)]])):
        f=dot(eq(a),vec[2048*i:2048*i+1024])
        tm=dot(eq(t),vec[2048*i+1024:2048*i+2048])
        z=add(z,mul(mul(f,tm),mul(coeff,dot(point.b,list(map(elt,y))))))
    assert sw.terminal(seed,pair,a,t,w)==z
    for j in [13,76,143,144,145,157]:
        h=w[:]
        h[j]=add(h[j],ONE)
        assert sw.terminal(seed,pair,a,t,h)!=z
print('48 adjacent transcript bindings and extension terminals, 288 altered state or increment reads, signed 48-bit endpoints')

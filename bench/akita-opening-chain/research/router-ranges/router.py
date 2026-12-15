"""I0258. Public router statements across the 24 odd layers."""
import hashlib,math,struct,functools
from early import eq,dot,ZERO,ONE,sub,add,mul,scale,low,H,r
from decision import total
if not __debug__:raise RuntimeError('assertions required')
SCALE=[16*math.floor(4096/(1+math.exp(-v/256))+0.5) for v in range(-16384,16384)]
PIN='b4e00c2160fbb78e0720864ed0a8c5f66af642021ed9bac507774e67f82d1ebc'
assert hashlib.sha256(struct.pack('<32768I',*SCALE)).hexdigest()==PIN
blocks=[(122,0),(123,0),(122,2),(122,3),(122,4)]
@functools.lru_cache(None)
def extra(l):
    if not l%2:return []
    a=[i for i,q in enumerate(low.roles[l]) if not q[2]]
    assert len(a)==14
    return a[:11]
def heights(l):
    a=[q[2] for q in low.roles[l]]
    for i in extra(l):a[i]=1024
    return a
def shape(l,v):
    for j,i in enumerate(extra(l)):
        assert v[i][:2]==[-1,0]
        v[i][0]=-2-j
    return v
def active(l,pt,bits):
    assert bits==20
    v={0:ZERO,128:eq(pt[7:10])[0],1024:ONE}
    h=heights(l)
    return dot(eq(pt[20:25]),[v[min(a,b)] for a,b in zip(h[::2],h[1::2],strict=True)])
low.active=active
low.mass=lambda l:(49+len(extra(l)))*(1<<20)+(l%2)*(1<<17)
labels={}
def register(l,s,raw):
    assert l%2
    v=struct.unpack('<1024h',raw)
    assert min(v)>=-16376 and max(v)<=16383
    labels[l,s]=H(raw),[(x%low.P,0) for x in v],[(SCALE[x+16384],0) for x in v]
def load(s,raw):
    assert len(raw)==24*2048
    for i in range(24):register(2*i+1,s,raw[2048*i:2048*(i+1)])
def bind(st,l,s):
    return H(b'I0258/winner'+st+labels[l,s][0]) if l%2 else st

def weights(l,s,p,pole,mix,st):
    if not l%2:return ZERO,[ZERO]*28,[],[]
    alias=eq([p[25]]+p[20:25])
    b=[scale(mul(mix,alias[i]),-pow(1<<low.roles[l][i][4],-1,low.P)) for i in extra(l)]
    beta=[mul(b[0],u) for u in eq(p[7:10])]
    gamma=r.elements(st+b'router',27)
    assert (l,s) in labels
    _,v,c=labels[l,s]
    goal=sub(mul(total(b),sub(pole,ONE)),add(scale(total(b[1:6]),2047),scale(total(b[6:]),65536)))
    direct=[sub(x,scale(y,131072)) for x,y in zip(b[1:6],b[6:],strict=True)]
    coeff=beta+direct+[scale(y,2) for y in b[6:]]+gamma[:10]
    tables=eq(p[:7])+eq(gamma[10:17])+eq(p[10:20])+eq(gamma[17:])+v
    return goal,coeff,tables,c

def rank(f,w):
    prefix,same=ZERO,ONE
    for a,b in zip(f,w,strict=True):
        prefix=add(mul(sub(ONE,a),b),mul(add(mul(a,b),mul(sub(ONE,a),sub(ONE,b))),prefix))
        same=mul(same,add(mul(a,b),mul(sub(ONE,a),sub(ONE,b))))
    return prefix,same
def cell(a,fw,ft,gf,gt,v,f,w,W,y,k,d):
    l=sub(W,scale(y,8))
    score=add(scale(k,8),l)
    lt,same=rank(f,w)
    keys=[add(y,(32768,0)),sub((32767,0),y),add(k,(2047,0)),sub((2047,0),k),
          l,sub((7,0),l),d,sub(sub(v,score),lt)]
    t=sub(y,k)
    eqs=[sub(mul(d,d),mul(t,t)),sub(scale(d,2047),mul(k,t)),mul(same,sub(v,score))]
    eqs.extend(mul(x,sub(x,ONE)) for x in w)
    return add(mul(mul(fw,ft),dot(a[:8],keys)),mul(mul(gf,gt),dot(a[18:],eqs)))

def terminal(data,u,t,p,vals):
    _,a,tab,c=data
    ft=eq(t)
    fu=eq(u[:7])
    wt=dot(ft,tab[256:1280])
    W=add(add(vals[150],(32768,0)),scale(vals[151],65536))
    bits=vals[143:150]
    z=cell(a,dot(fu,tab[:128]),wt,dot(fu,tab[128:256]),dot(ft,tab[1280:2304]),
           dot(ft,tab[2304:]),u[:7],bits,W,*vals[152:155])
    y=add(dot(a[8:13],vals[124:129]),mul(dot(c,ft),dot(a[13:18],vals[101:106])))
    return add(mul(eq(u[7:])[0],z),mul(mul(dot(eq(p[:10]),eq(u)),wt),y))

"""I0259 and I0260. Public boundary points, exact norm and embedding read."""
from typing import NamedTuple
import hashlib,math,struct
from early import H,r,j,ZERO,ONE,low,mul,add,sub,dot,little,scale,read,eq
if not __debug__:raise RuntimeError('assertions required')
P=low.P
V=202048
DIM=5120
EMB=bytes.fromhex('81c50fde056f450d25b250ea9784d4ed62e58f29793b2ff46ba1d68a26a129e5')
DOMAIN=b'I0259/residual/v1'
def pin(reg):
    import queries as q
    assert len(reg)==256
    return H(b'I0260/weights'+bytes.fromhex(q.catalog)+EMB+reg)
def request(s,raw,digests):
    assert 0<=s<24 and len(raw)==4096 and len(digests)==24*32 and H(digests)==j.old.REQUESTS
    assert hashlib.sha256(raw+struct.pack('<II',1023,1024)).digest()==digests[32*s:32*(s+1)]
    ids=struct.unpack('<1024I',raw)
    assert max(ids)<V
    return ids
def final(raw):
    assert len(raw)==40960
    x=struct.unpack('<5120q',raw)
    assert max(map(abs,x))<=127*(256**5-1)//255
    e=sum(y*y for y in x)+53687
    assert e<1<<78
    sigma=math.isqrt(e)
    rc=((1<<43)+(sigma>>1))//sigma
    w=[(a*rc+(1<<31))>>32 for a in x]
    assert min(w)>=-32768 and max(w)<=32639
    return [max(-2047,min(2047,y)) for y in w]
def head(raw,q,value):
    assert len(q)==13 and dot(eq(q)[:DIM],[(v%P,0) for v in final(raw)])==value
def bind(cap,raw):
    assert len(raw)==40960
    return H(b'public last state'+cap+raw)
def boundary(base,reg,pinned,l):
    assert len(base)==len(pinned)==32 and len(reg[l])==256 and 0<=l<48
    first=reg[l-1] if l else pinned+j.old.REQUESTS
    return H(DOMAIN+base+bytes([l])+first+reg[l])
class Edge(NamedTuple):
    digest:bytes
    f:list
    t:list
    b:list
    value:tuple
def edge(digest,value):
    a=r.elements(digest,25)
    return Edge(digest,a[:10],a[10:20],a[20:],value)
def last(base,reg,s,raw):
    digest=H(DOMAIN+base+bytes([48,s])+reg[47]+raw)
    a=r.elements(digest,15)
    x=struct.unpack('<5120q',raw)
    f,b=a[:10],a[10:]
    row=eq(f)
    v=dot(b,[dot(row,[(a%P,0) for a in x[i:i+1024]]) for i in range(0,DIM,1024)])
    return Edge(digest,f,[ONE]*10,b,v)
def link(cap,pair):
    return H(b'both edges'+cap+b''.join(x.digest+little([x.value]) for x in pair))
def weights(st,pair):
    a=r.elements(st+b'state',2)
    return (dot(a,[z.value for z in pair]),
            [mul(c,b) for c,z in zip(a,pair,strict=True) for b in z.b],
            sum((eq(z.f)+eq(z.t) for z in pair),[]))
def terminal(st,pair,u,t,w):
    import queries as q
    x=[add(scale(w[145+3*i],1<<32),add(scale(add(w[144+3*i],(32768,0)),65536),
           add(w[143+3*i],(32768,0)))) for i in range(5)]
    y=[add(x[i],add(q.decoded(w,7+i),q.decoded(w,44+i))) for i in range(5)]
    return dot(r.elements(st+b'state',2),[mul(mul(q.overlap(z.f,u),q.overlap(z.t,t)),dot(z.b,v))
        for z,v in zip(pair,[x,y],strict=True)])
def aggregated(ids,t):
    # Sum, rather than overwrite, contributions from duplicate tokens.
    out={}
    for v,w in zip(ids,eq(t),strict=True):
        out[v]=add(out.get(v,ZERO),w)
    return out
def token_eval(ids,t,p):
    assert len(p)==18 and len(ids)==1024
    lo,hi=eq(p[:9]),eq(p[9:])
    return dot(eq(t),[mul(lo[v&511],hi[v>>9]) for v in ids])
def combine(b,p,values):
    assert len(p)==18 and len(b)==5
    def cell(i):
        return add(add(values[i],(32768,0)),scale(values[i+1],65536))
    return dot(eq(p[14:]),[dot(b,[cell(10*k+2*g) for g in range(5)]) for k in range(16)])
def initial(digest):return H(b'I0260/tokens'+digest)
def split(raw):
    import queries as q
    data=q.Reader(raw)
    reg=data.take(256)
    n=len(raw)-256-24*(1+18*3)*16-q.M*16
    assert 0<n<1<<20
    slots=[bytearray(struct.pack('<I',n)+reg) for _ in range(24)]
    for i in range(19):
        row=[read(data.take(48 if i else 16)) for _ in slots]
        digests=[j.digest(s,x) for s,x in enumerate(row)]
        for s,buf in enumerate(slots):
            if i:buf.extend(little(row[s][::2]))
            buf.extend(j.path(digests,s))
    end=data.take(16*q.M+n)
    data.done()
    return [bytes(x)+end for x in slots]
def verify(packet,pinned,first,s,ids):
    import queries as q
    data=q.Reader(packet)
    n,=struct.unpack('<I',data.take(4))
    assert 0<n<1<<20
    reg=data.take(256)
    assert pin(reg)==pinned
    path=j.path_bytes(s)
    v=first.value
    st=j.absorb(initial(first.digest),s,[v],data.take(path))
    p=[]
    for _ in range(18):
        a,c=read(data.take(32))
        row=[a,sub(v,a),c]
        st=j.absorb(st,s,row,data.take(path))
        p.append(r.draw(st))
        v=r.evaluate(row,p[-1])
    values=read(data.take(16*q.M))
    assert v==mul(token_eval(ids,first.t,p),combine(first.b,p,values)),'token lookup'
    sig=data.take(n)
    data.done()
    return reg+q.statement(st,p[:10],first.f+p[10:14],values)+struct.pack('<Q',n)+sig

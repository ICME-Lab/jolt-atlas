"""I0254 public reduction and per-recipient reader. No PyTorch or device dependency."""
import functools,hashlib,struct,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'early-inputs'))
import early as e
from early import low,j,r,m,read,little,eq,dot,ZERO,ONE,sub,add,mul,scale,H
if not __debug__:raise RuntimeError('assertions required')
L,M,B,S,N=24,194,4,4096,1<<20
catalog='22e5a2033eb73224194b45fb1158b68ec44795c7ce2fa2cad3155111e0b65cc7'
TAG=b'I0254/trace-slot-129/S16/feature-time-addr/v1'+bytes.fromhex(catalog)
def parts(l):return e.route(l),e.rotary(l)
def stamp(pin,layers):
    assert list(layers)==sorted(set(layers)) and layers and 0<=layers[0]<=layers[-1]<48
    return H(TAG+e.start(pin)+bytes(layers))
def scope(base,l,reg):
    assert len(reg)==256
    return H(b'commit'+base+bytes([l])+reg)
original=low.begin
def install(pin,layers,registry):
    base=stamp(pin,layers)
    def bound(l,s,h,bits):
        st,poles=original(l,s,h,bits)
        if l not in layers:return st,poles
        st=H(b'low'+scope(base,l,registry[l])+st)
        return st,r.elements(st,2)
    low.begin=bound
    return base
def interp(v,x):
    result=ZERO
    for i,a in enumerate(v):
        w=ONE
        z=1
        for k in range(len(v)):
            if k!=i:
                w=mul(w,sub(x,(k,0)))
                z*=i-k
        result=add(result,scale(mul(a,w),pow(z,-1,low.P)))
    return result
def layout(c):
    if c<6:return 2*c,2,0
    if c==6:return 12,1,0
    if c<12:return 13+3*(c-7),3,0
    if c<28:return 28+2*(c-12),2,128
    if c<44:return 60+c-28,1,0
    if c<49:return 76+3*(c-44),3,0
    return 122,2,0
def decoded(w,c):
    i,n,b=layout(c)
    x=w[i+n-1]
    for k in range(n-2,-1,-1):
        x=add(scale(x,65536),add(w[i+k],(32768,0)))
    return sub(x,(b,0))
def corner(a,b):return add(sub(ONE,add(a,b)),scale(mul(a,b),2))
def overlap(x,y):
    z=ONE
    for a,b in zip(x,y,strict=True):z=mul(z,corner(a,b))
    return z
def factors(l,p,pole,corr,q,inputs,combine):
    # Dummy sites contribute 1 / lift even in empty roles.
    routed,rp=parts(l)
    aliases=eq([p[25]]+p[20:25])
    mask=eq(p[7:10])[0]
    const=ZERO
    high=[ZERO]*50
    for (name,idx,h,k,ex),a in zip(low.roles[l],aliases,strict=True):
        v=pow(1<<ex,-1,low.P)
        base=(v,0)
        if h:
            pos=e.semantic[name]+idx
            high[pos]=scale(mul(a,combine[0]),v<<17)
            shifted=sub(scale(pole,v),(1<<(k-1),0))
            base=shifted if h==1024 else add(base,mul(mask,sub(shifted,base)))
        const=add(const,mul(a,base))
    assert len(inputs)==e.nf(l)
    start=dot(combine[:1+len(inputs)],[sub(corr,const)]+inputs)
    # Each ordinary bank pads to the layer's full column domain.
    highq=eq(q[10:])
    def w(j,n=5):return [mul(combine[j+1],a) for a in highq[:n]]
    ctrl=high+w(0)+w(1)+w(2)+(w(4) if rp else [ZERO]*5)
    if routed:
        top=eq(q[17:])
        def sel(j,n):return [mul(combine[j+1],a) for a in top[:n]]
        ctrl+=sel(len(inputs)-2,5)+w(3,8)+sel(len(inputs)-1,8)+q[10:17]
    else:ctrl+=[ZERO]*5+w(3,16)+[ZERO]*7
    assert len(ctrl)==98
    return start,ctrl

@functools.lru_cache(maxsize=1)
def trig():
    c,s=j.trig()
    return list(zip(*[iter(c)]*64)),list(zip(*[iter(s)]*64))
def turn(p,x,t):
    # Contract all adjacent-row pairs first. Handle the sine transpose explicitly.
    a,b=eq(p[:7]),eq(x)
    ct,st=trig()
    co=[add(mul(a[i],b[i]),mul(a[i+1],b[i+1])) for i in range(0,128,2)]
    si=[sub(mul(a[i+1],b[i]),mul(a[i],b[i+1])) for i in range(0,128,2)]
    k=[mul(u,v) for u,v in zip(eq(p[10:20]),eq(t),strict=True)]
    def coefficients(table):
        out=[]
        w0=[z[0] for z in k]
        w1=[z[1] for z in k]
        for col in zip(*table):
            out.append((sum(map(int.__mul__,col,w0))%low.P,sum(map(int.__mul__,col,w1))%low.P))
        return out
    return add(dot(co,coefficients(ct)),dot(si,coefficients(st)))
def terminal(l,p,first,q,u,t,a,vals):
    # Independent CPU reconstruction from terminal reads alone.
    routed,rp=parts(l)
    w=vals[:129]
    z=vals[129:]
    assert len(z)==7
    h=dot(a[:49],[decoded(w,i) for i in range(49)])
    row=overlap(p[:10],u)
    active=mul(overlap(p[:7],u[:7]),mul(eq(p[7:10])[0],eq(u[7:])[0]))
    g=add(mul(h,row),mul(active,mul(a[49],decoded(w,49))))
    ex=overlap(z,q[10:17]) if routed else ZERO
    x=dot(a[50:65],w[91:106])
    y=dot(a[70:75],w[124:129])
    for b in range(16):
        v=mul(a[75+b],mul(w[106+b],w[60+b]))
        if routed and b>=8:y=add(y,v)
        else:x=add(x,v)
    tw=overlap(p[10:20],t)
    plain=mul(mul(tw,overlap(p[:7],first)),add(x,mul(ex,y)))
    rot=mul(turn(p,first,t),dot(a[65:70],w[91:96])) if rp else ZERO
    return add(mul(tw,g),mul(overlap(q[:10],u),add(plain,rot)))
def check_end(s,t,u,b,w,values,lam):
    assert len(values)==M and len(b)==14 and len(t)==10
    ordinary=overlap(u,b[:10])
    y=eq(b[10:])
    x=eq(b[:10])
    claim=ZERO
    for i,k in enumerate(lam):
        m0,offset=divmod(s*129+(i if i<129 else 122),16)
        q=ordinary if i<129 else x[128+i-129]
        claim=add(claim,mul(mul(k,q),mul(y[offset],values[m0])))
    assert w==claim,'packed'
def statement(st,t,b,values):
    point=b[:10]+t+b[10:]
    data=little(point+values)
    return H(b'open'+st+data)+data
def groups():return [5]+[4]*10+[11]*10+[136]+[3]*14
def record_bytes():return 256+L*sum(groups())*16+16*M
def payload(s):return 4+256+36*j.path_bytes(s)+16*(130+136+28+M)
class Reader:
    def __init__(self,b):self.raw=b;self.off=0
    def take(self,n):
        a=self.raw[self.off:self.off+n]
        assert len(a)==n
        self.off+=n
        return a
    def done(self):assert self.off==len(self.raw)
def split(record):
    r0=Reader(record)
    reg=r0.take(256)
    n=len(record)-record_bytes()
    assert 0<n<1<<20
    items=[bytearray(struct.pack('<I',n)+reg) for _ in range(L)]
    for i,count in enumerate(groups()):
        row=[read(r0.take(16*count)) for _ in range(L)]
        digests=[j.digest(s,a) for s,a in enumerate(row)]
        for s,a in enumerate(row):
            if i==21:items[s].extend(little(a))
            elif i:items[s].extend(little(a[:1]+a[2:]))
            items[s].extend(j.path(digests,s))
    shared=r0.take(16*M+n)
    r0.done()
    out=[bytes(v)+shared for v in items]
    assert all(len(z)==payload(s)+n for s,z in enumerate(out))
    return out
def verify(base,l,s,packet,cap,p,pole,corr,first,q,inputs):
    data=Reader(packet)
    n,=struct.unpack('<I',data.take(4))
    assert len(packet)==payload(s)+n and 0<n<1<<20
    reg=data.take(256)
    path=j.path_bytes(s)
    st=j.absorb(scope(base,l,reg),s,m.capitem(cap,ZERO),data.take(path))
    v,a=factors(l,p,pole,corr,q,inputs,r.elements(st+b'trace',8))
    def rows(st,value,count,degree):
        query=[]
        for _ in range(count):
            raw=read(data.take(degree*16))
            raw.insert(1,sub(value,raw[0]))
            st=j.absorb(st,s,raw,data.take(path))
            x=r.draw(st)
            value=interp(raw,x) if degree>2 else r.evaluate(raw,x)
            query.append(x)
        return st,value,query
    st,v,u=rows(st,v,10,3)
    st,v,t=rows(st,v,10,10)
    vals=read(data.take(136*16))
    assert v==terminal(l,p,first,q,u,t,a,vals),'trace'
    st=j.absorb(st,s,vals,data.take(path))
    lam=r.elements(st+b'planes',136)
    st,w,b=rows(st,dot(lam,vals),14,2)
    values=read(data.take(16*M))
    check_end(s,t,u,b,w,values,lam)
    sig=data.take(n)
    data.done()
    return reg+statement(st,t,b,values)+struct.pack('<Q',n)+sig
def check(exe,schedule,claims):
    assert hashlib.sha256((schedule/'trace.akita').read_bytes()).hexdigest()==catalog
    assert claims
    subprocess.run([str(exe.resolve()),'check'],input=b''.join(b'O'+x for x in claims)+b'Q',cwd=schedule,check=True)

"""Integer, limb, interpolation and physical address controls for I0258."""
import ctypes as ct,hashlib,struct,sys
import numpy as np
import queries as q
import router as u0
from queries import low,eq,dot,mul,sub,scale,add,ONE,ZERO,r
from router import total
P=low.P
lib=ct.CDLL(sys.argv[1])
ptr=ct.c_void_p
lib.fieldU.argtypes=[ptr,ptr,ptr]
lib.keyRowU.argtypes=[ct.c_int]*3+[ptr,ptr]
def elt(v):return (int(v)%P,0)
def take(n,k):return r.elements(k.encode(),n)
def bits(n,k=7):return [elt((n>>i)&1) for i in range(k)]
def prod(v):
    out=ONE
    for y in v:out=mul(y,out)
    return out
def checkfield(args,coeff,expected):
    x=np.array(args,dtype='<u8')
    a=np.array(coeff,dtype='<u8')
    y=np.empty(2,'<u8')
    lib.fieldU(x.ctypes.data,a.ctypes.data,y.ctypes.data)
    assert tuple(map(int,y))==expected
# All defined integer scores. Form the low word by floor division, independent of the bit mask.
W=np.arange(-262144,262144,dtype='i8')
y,l=np.divmod(W,8)
k=y.clip(-2047,2047)
d=np.abs(y-k)
score=k*8+l
assert (score.min(),score.max())==(-16376,16383)
assert np.all(d*d==(y-k)**2) and np.all(k*(y-k)==2047*d)
assert score[16383+262144]>score[16384+262144]
assert score[-16377+262144]>score[-16376+262144]
assert np.count_nonzero(y>32639)==1024
assert max(d)==30721 and max(u0.SCALE)==65536 and min(u0.SCALE)==0
for h in [512,1024,2048,4096]:
    for rem in [0,h-1,h,2*h-1]:
        a=2*h*W-h+rem
        b=(a+h)*(65536//h)-131072*W
        assert b.min()>=0 and b.max()<131072 and np.array_equal(W,(a+h)//(2*h))
for v0 in [-16376,-4097,-1,0,1,4097,16383]:
    c=u0.SCALE[v0+16384]
    m=np.arange(-2047,2048,dtype='i8')
    xr=(c*m+32768)//65536
    assert abs(xr).max()<=2047 and (xr+2047).min()>=0
    for off in (-1,0,1):
        b=2*(c*m+32768-65536*(xr+off))
        assert ((b>=0)&(b<131072)).all()==(off==0)
    if not v0:assert c==32768 and xr[2046]==0 and xr[2048]==1
print('524288 wide logits, four shifts, two clamp reversals, full and replay endpoints, 4095 inputs per scale and both ties')
for w in range(128):
    for i in range(128):
        assert u0.rank(bits(i),bits(w))==(elt(i<w),elt(i==w))
    a=np.full(128,-1)
    a[w:]=0
    v=a[w]
    gaps=v-a-(np.arange(128)<w)
    assert gaps.min()>=0 and a.argmax()==w
    assert (gaps+1).min()>=0 and a[w]!=v+1
    if w:a[w-1]=0; assert (v-a-(np.arange(128)<w)).min()<0
for a0 in range(6):
    aa=take(14,'r'+str(a0))
    f,z=aa[:7],aa[7:]
    e0,e1=eq(f),eq(z)
    expected=total(mul(a,total(e1[i+1:])) for i,a in enumerate(e0))
    assert u0.rank(f,z)==(expected,dot(e0,e1))
print('16384 first differences and 128 tied suffixes, raised scores and non-Boolean prefix contractions')
# Evaluate every key lane in host-compiled device arithmetic at three rows.
w=np.zeros((143,1024,1024),'<i2')
labels=np.zeros((1024,3),'<i4')
rng=np.random.default_rng(258)
for t in [0,127,1023]:
    ids=rng.integers(0,524288,size=128)
    ids[:7]=np.array([-262144,262143,16383,16384,-16377,0,32639*8+7])+262144
    a=W[ids]
    w[122,t,:128]=a%65536-32768
    w[123,t,:128]=a//65536
    w[122,t,256:384]=y[ids]
    w[122,t,384:512]=k[ids]
    w[122,t,512:640]=d[ids]
    top=score[ids]
    ix=top.argmax()
    c=u0.SCALE[top[ix]+16384]
    labels[t]=top[ix],ix,c
    norm=rng.integers(-2047,2048,(5,1024))
    sel=(c*norm+32768)//65536
    w[101:106,t]=norm
    w[124:129,t]=sel
    A=np.concatenate([y[ids]+32768,32767-y[ids],2047+k[ids],2047-k[ids],
        l[ids],7-l[ids],d[ids],top[ix]-top-(np.arange(128)<ix)])
    rows=[A,*(sel+2047),*(2*(norm*c+32768-65536*sel))]
    for j,row in enumerate(rows):
        assert row.min()>=0 and row.max()<131072
        assert all(lib.keyRowU(j,i,t,w.ctypes.data,labels.ctypes.data)==v for i,v in enumerate(row))
print('33792 host-compiled key lanes at three times including packed limb and partial router rows')
p=take(26,'pressure')
pole,mix=take(2,'sign')
t,u=take(10,'times'),take(10,'features')
ft,fu=eq(t),eq(u)
for l0 in range(48):
    heights=u0.heights(l0)
    assert sum(heights)*1024==low.mass(l0)
    assert len(u0.extra(l0))==11*(l0%2)
    low.factor(l0)
    flags=[int((i%1024)<min(heights[j*2:j*2+2])) for j in range(32) for i in range(1024)]
    assert low.active(l0,p,20)==dot(eq(p[:10]+p[20:25]),list(map(elt,flags)))
    if not l0%2:continue
    vlist=rng.integers(-16376,16384,1024)
    raw=struct.pack('<1024h',*vlist)
    u0.register(l0,0,raw)
    st=u0.bind(b'one',l0,0)
    data=u0.weights(l0,0,p,pole,mix,st)
    goal,a,tab,sc=data
    assert len(a)==28 and len(tab)==3328
    # Expand both replacements using the original physical side and pair address.
    dummy,change=ZERO,ZERO
    coefficients=[]
    for h in u0.extra(l0):
        side,pair=h%2,h//2
        alias=mul(eq(p[20:25])[pair],eq([p[25]])[side])
        b=scale(mul(mix,alias),pow(2,-low.roles[l0][h][-1],P))
        coefficients.append(b)
        dummy=add(dummy,b)
        change=add(change,mul(b,pole))
    assert sub(sub(dummy,change),goal)==total(scale(x,-(2047 if j<6 else 65536)) for j,x in enumerate(coefficients) if j)
    # A different expansion at arbitrary extension coordinates. Use direct equality enumeration.
    vals=take(155,'read'+str(l0))
    W0=add(add(vals[150],elt(32768)),scale(vals[151],65536))
    y0,k0,d0=vals[152:155]
    v0=dot(ft,list(map(elt,vlist)))
    addr=vals[143:150]
    g=r.elements(st+b'router',27)
    fw=dot(eq(p[:7]),eq(u[:7]));tw=dot(eq(p[10:20]),ft)
    gf=dot(eq(g[10:17]),eq(u[:7]));gt=dot(eq(g[17:]),ft)
    z0=u0.cell(a,fw,tw,gf,gt,v0,u[:7],addr,W0,y0,k0,d0)
    checkfield([W0,y0,k0,d0]+u[:7]+addr+[fw,tw,gf,gt,v0],a,z0)
    rw=eq(addr)
    earlier=total(mul(x,total(rw[i+1:])) for i,x in enumerate(eq(u[:7])))
    l1=sub(W0,scale(y0,8));R=add(l1,scale(k0,8))
    keys=[add(y0,elt(32768)),sub(elt(32767),y0),add(k0,elt(2047)),sub(elt(2047),k0),l1,sub(elt(7),l1),d0,sub(sub(v0,R),earlier)]
    h=sub(y0,k0)
    delta=[sub(mul(d0,d0),mul(h,h)),sub(scale(d0,2047),mul(k0,h)),mul(dot(eq(u[:7]),rw),sub(v0,R))]
    delta.extend(sub(mul(x,x),x) for x in addr)
    chk=sub(prod([gf,gt,dot(g[:10],delta)]),prod([fw,tw,coefficients[0],dot(eq(p[7:10]),keys)]))
    assert z0==chk
    cc=dot(ft,list(map(elt,(u0.SCALE[i+16384] for i in vlist))))
    xr=vals[124:129]
    r1=[scale(sub(mul(cc,m),scale(z,65536)),2) for z,m in zip(xr,vals[101:106])]
    expectation=sub(mul(chk,eq(u[7:])[0]),prod([tw,dot(eq(p[:10]),fu),dot(coefficients[1:],xr+r1)]))
    assert u0.terminal(data,u,t,p,vals)==expectation
    # Every repeated read contributes independently to the same physical PCS value.
    s=l0//2
    b=take(14,'pcs'+str(s));lam=take(155,'mix'+str(s));end=take(215,'terminal')
    weights=eq(b)
    def at(plane,i):return mul(end[(143*s+plane)//16],weights[((143*s+plane)%16)*1024+i])
    z=ZERO
    for i0,alpha in enumerate(lam):
        if i0<143:v=dot(fu,[at(i0,j) for j in range(1024)])
        elif i0<150:v=at(122,128+i0-143)
        else:
            plane,block=u0.blocks[i0-150]
            v=dot(eq(u[:7]),[at(plane,block*128+j) for j in range(128)])
        z=add(z,mul(alpha,v))
    q.check_end(s,t,u,b,z,end,lam)
    for j in range(150,155):
        bad=lam[:]
        bad[j]=add(bad[j],ONE)
        try:q.check_end(s,t,u,b,z,end,bad)
        except AssertionError:pass
        else:raise AssertionError('unbound terminal')
print('48 live masks and masses, 24 independent signed corrections and extension terminals, 120 invalid additional reads rejected')
for k0,y0,d0 in [(123,200,77),(2047,2049,-2),(-2047,3000,5047)]:
    assert d0<0 or 2047*d0!=k0*(y0-k0) or d0*d0!=(y0-k0)**2
for j in range(7):
    x=[ZERO]*7;x[j]=elt(2)
    assert u0.cell(a,ONE,ONE,ONE,ONE,ZERO,bits(0),x,ZERO,ZERO,ZERO,ZERO)!=u0.cell(a,ONE,ONE,ONE,ONE,ZERO,bits(0),[ZERO]*7,ZERO,ZERO,ZERO,ZERO)
print('invalid clipping distance, wrong sign, mismatched endpoint and non-Boolean selections rejected')

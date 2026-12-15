"""Independent single-cell sums, public transpose, signed endpoints and padding."""
import ctypes as ct,struct,sys,hashlib
from pathlib import Path
import numpy as np
import queries as q
from queries import e,low,j,r,H,eq,add,mul,sub,scale,dot,ONE,ZERO
lib=ct.CDLL(sys.argv[1])
lib.digitsT.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int]
lib.digitsT.restype=ct.c_bool
def number(x):return (int(x)%low.P,0)
def ms(*xs):
    a=ONE
    for x in xs:a=mul(a,x)
    return a
def cp(n):return [ONE if n>>j&1 else ZERO for j in range(10)]
def turn(p,first,t):
    cp0,sp0=j.trig()
    a,b=eq(p[:7]),eq(first)
    x=ZERO
    for i in range(128):
        pos=t*64+i//2
        v=add(scale(a[i],cp0[pos]),scale(a[i^1],(-1 if i&1 else 1)*sp0[pos]))
        x=add(x,mul(b[i],v))
    return mul(x,eq(p[10:20])[t])
def run(l,k,t,h):
    routed,rp=q.parts(l)
    coin=r.elements(H(bytes([l,h])+struct.pack('<II',k,t)),80)
    p=coin[:26]
    first=coin[26:33]
    points=coin[33:33+e.bits(l)]
    combine=coin[55:63]
    pole=coin[64]
    raw=np.zeros(50,dtype='<i8')
    for c in range(50):
        w=27 if c<6 else 16 if c==6 or 28<=c<44 else 41 if 7<=c<12 or 44<=c<49 else 19 if c==49 else 23
        v=(1<<(w-1))
        raw[c]=(-v if (c+h)%2 else v-1)-(128 if 12<=c<28 else 0)
    if h==0:raw[32]=0
    packed=np.zeros(129,dtype='<i2')
    assert lib.digitsT(raw.ctypes.data,packed.ctypes.data,routed)
    packed[91:106]=np.arange(-2047,-2047+15)
    packed[106:122]=np.arange(4080,4096)
    if routed:packed[124:129]=np.arange(2047,2042,-1)
    vals=list(map(number,packed))
    for c in range(49+int(routed)):assert q.decoded(vals,c)==number(raw[c])
    vals.extend(number((h>>j0)&1) if routed else ZERO for j0 in range(7))
    if routed and k>=128:
        vals[122]=number((h>>(k-128))&1) if k<135 else ZERO
        vals[123]=ZERO
    y=eq(p[:10])[k]
    clock=eq(p[10:20])[t]
    alpha=dot(eq(p[:7]),eq(first))
    normal=mul(clock,alpha)
    rot=turn(p,first,t) if rp else ZERO
    assert not rp or rot==q.turn(p,first,cp(t))
    # Sum dummy, live affine and the single nonzero signed word separately.
    corr=ZERO
    weights=eq([p[25]]+p[20:25])
    for weight,(name,idx,height,shift,ex) in zip(weights,low.roles[l],strict=True):
        inv=pow(1<<ex,-1,low.P)
        live=ZERO if height==0 else ONE if height==1024 else eq(p[7:10])[0]
        affine=sub(scale(pole,inv),number((1<<shift)//2))
        corr=add(corr,mul(weight,add(mul(live,affine),scale(sub(ONE,live),inv))))
        if k<height:
            c=e.semantic[name]+idx
            corr=add(corr,scale(ms(y,clock,weight),int(raw[c])*(1<<(17-ex))))
    def project(v,select,tw):
        n=128 if select else 1
        entries=eq(points[10:])
        return ms(tw,eq(points[:10])[k],dot(v,[entries[a*n+(h if select else 0)] for a in range(len(v))]))
    down=[mul(a,u) for a,u in zip(vals[106:122],vals[60:76])]
    inputs=[project(vals[j0:j0+5],False,normal) for j0 in (91,96,101)]
    inputs.append(project(down[:8] if routed else down,False,normal))
    if rp:inputs.append(project(vals[91:96],False,rot))
    if routed:inputs.extend([project(vals[124:129],True,normal),project(down[8:],True,normal)])
    start,a=q.factors(l,p,pole,corr,points,inputs,combine)
    observed=q.terminal(l,p,first,points,cp(k),cp(t),a,vals)
    assert start==observed,(l,k,t,h,start,observed)
    for i in range(1+len(inputs)):
        changed=[corr]+inputs
        changed[i]=add(changed[i],ONE)
        claim,_=q.factors(l,p,pole,changed[0],points,changed[1:],combine)
        assert claim!=observed
for l in (0,1,3,45,47):
    for i,t,h in [(0,0,0),(127,1023,116),(128,4,127),(134,1023,64),(511,13,1),(1023,99,73)]:run(l,i,t,h)
bad=np.zeros(50,dtype='<i8')
v=np.zeros(129,dtype='<i2')
for i in range(50):
    for delta in (0,-1):
        _,count,bias=q.layout(i)
        bits=16*count-1
        bad[i]=(1<<bits if delta==0 else -(1<<bits)-1)-bias
        assert not lib.digitsT(bad.ctypes.data,v.ctypes.data,1)
    bad[i]=0
assert hashlib.sha256(Path('trace.akita').read_bytes()).hexdigest()==q.catalog
print('checked 30 complete single-cell identities, dense and routed, both rotations, row mask, seven selectors, SiLU and up')
print('rejected 100 off-by-one signed overflow cases and every individual high or input change')
print('per-client trace bytes excluding PCS',q.payload(0),q.payload(23),'archive bytes excluding PCS',q.record_bytes())

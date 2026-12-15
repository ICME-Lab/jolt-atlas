"""I0264. Independent integer, mirrored scan and adaptive read checks."""
import ctypes as ct,math,sys
from pathlib import Path
import numpy as np
import attention as a,queries as q
from attention import ONE,ZERO,r,eq,add,sub,mul,scale,dot,total,little,read
lib=ct.CDLL(sys.argv[1])
ptr=ct.c_void_p
lib.testA.argtypes=[ct.c_int,ct.c_int,ptr,ptr]
lib.keyCheckA.argtypes=[ptr]*9+[ct.c_int]*2
lib.keyCheckA.restype=None
lib.evalCheckA.argtypes=[ptr]*4
lib.evalCheckA.restype=None
if not __debug__:raise RuntimeError('assertions required')
assert (np.fromfile('KL.bin',dtype='<i4')[:624].reshape(48,13)[:,11]==7).all()
table=np.frombuffer(a.raw,'<i4').reshape(-1,4)
codes=np.empty(2,'<i2')
def call(x,y):return lib.testA(x,y,table.ctypes.data,codes.ctypes.data)
def ex(x):return math.floor(4096*math.exp(-min(2307,x>>7)/256)+0.5)
maxd=256*2047**2
cases=set(range(295297))
for _,x,y,_ in a.rows[48224:99407]:
    last=x+(15 if y else 32767)
    cases.update([x-1,x,last,last+1])
    assert ex(x)==ex(last)==y and 0<=x<=last<=maxd
assert call(-1,4096) and call(maxd+1,0)
for x in sorted(cases-{maxd+1,-1}):
    y=ex(x)
    assert call(x,y^1) and not call(x,y)
    z,t=map(int,codes)
    assert a.rows[z+32768+48224]==(1,x-t,y,0)
    assert 0<=t<(16 if y else 32768)
for kind,x,y,z in a.rows[:48224]:
    assert not kind and 0<=x<(16 if y else 32768) and not z
print('matched gaps and rejected wrong weights at',len(cases),'inputs including both invalid endpoints, exact starts, overlaps and zero tail')
def flat(x):
    return np.frombuffer(little(x),'<u8').reshape(-1,2)
def pair(x):return tuple(map(int,x))
def args(*x):return [v.ctypes.data for v in x]
rng=np.random.default_rng(264)
seed=r.hash256(b'causal check')
def draws(label,n):return r.elements(seed+label,n)
p,g,v,k,u,coins=[draws(bytes([i]),n) for i,n in enumerate((26,23,25,16,16,4))]
field,hs,constant=equ=a.equations(p,g,v,coins)
f=flat(sum(field+hs,[]))
b=flat(eq(g[:7]))
kh=eq(k[10:])
guard=a.guard(seed)
delta,lam,rho=a.roles(p)
cell,time=eq(p[:10]),eq(p[10:19])
mass,_=a.prefix(cell,time,[ZERO]*1024)
guardflat=flat(eq(guard[:10])+eq(guard[10:16])+kh+cell+time+mass+delta)
w=np.zeros((282,1024,1024),dtype='<i2')
sel=np.zeros((1024,64),'<i2')
z=np.zeros((2,64,1024,2),'<u8')
col=np.zeros((2,64,1024,128,2),'<u8')
key=np.zeros((16,64,1024,2),'<u8')
row=np.zeros((28,64,1024,2),'<u8')
hlist=[0,4,5,7,8,19,20,34,35,39,40,63]
for h in hlist:
    if h>=40:continue
    sel[:,h]=[int(rng.integers(i+1)) if i%3 else i for i in range(1024)]
    sel[512,h]=511
    sel[1023,h]=[0,999,1023][h%3]
    for t in range(10):w[193,:,64*t+h]=(sel[:,h]>>t)&1
    s0=slice(128*(h%8),128*(h%8+1))
    s1=slice(128*(h//5),128*(h//5+1))
    for kk,sl in [(179+h//8,s0),(184,s1)]:w[kk,:,sl]=rng.integers(-2047,2048,(1024,128))
    z[:,h]=flat(draws(b'z'+bytes([h]),2048)).reshape(2,1024,2)
F,T=eq(g[7:17]),eq(p[10:20])
cu,ct=eq(v[:10]),eq(v[10:19])
hg,hv=eq(g[17:]),eq(v[19:])
for h in hlist:
    c=(h*61+7)%128
    lib.keyCheckA(*args(w,sel,z,b,f,guardflat,col,key,row),h,c)
    assert read(key[2,h].tobytes())==cell[::-1]
    assert read(key[3,h].tobytes())==cu[::-1]
    if h>=40:
        assert not key[[0,1,4,5,6,7,8,9,10,11,12,13,14,15],h].any() and not row[8:18,h].any()
        assert (row[7,h,:,0]==1).all()
        continue
    for i in (0,1,256,511,512,513,1019,1023):
        chosen=int(sel[i,h])
        ids=list(range(i+1))
        if i>=512:ids[chosen]=i;ids.pop()
        assert sorted(ids)==[j for j in range(i+1) if j!=chosen or i<512]
        f0=128*(h//5)+c
        od=0 if i<512 else 1023
        y=total(scale(cell[abs(od-j)],int(w[184,chosen,f0])-int(w[184,j2,f0])) for j,j2 in enumerate(ids))
        assert pair(col[1,h,i,c])==mul(delta[h],mul(time[abs(i-od)],y))
        assert pair(col[0,h,i,c])==(int(w[179+h//8,i,128*(h%8)+c])%a.low.P,0)
        assert pair(key[0,h,i])==total(scale(b0,int(t)) for b0,t in zip(eq(g[:7]),w[184,i,128*(h//5):128*(h//5+1)]))
        assert pair(row[6,h,i])==mul(eq(guard[:10])[i],eq(guard[10:16])[h])
        assert not pair(row[7,h,i])[0]
        assert sum(int(row[8+j,h,i,0])<<j for j in range(10))==chosen<=i
    # A direct transpose by reducing four independent row scans over the mirrors.
    K=read(key[0,h].tobytes())
    V=read(key[1,h].tobytes())
    Q=read(key[10,h].tobytes())
    O=read(key[11,h].tobytes())
    lo=hi=lv=hv0=ZERO
    slo=shi=ZERO
    score=bracket=missing=ZERO
    for i in range(1024):
        j=int(sel[i,h])
        lo=add(lo,mul(cell[i],K[i]))
        lv=add(lv,mul(cu[i],V[i]))
        slo=add(slo,cell[i])
        if i<512:
            y=mul(time[i],sub(mul(slo,K[j]),lo))
            m=mul(ct[i],total(cu[:i+1]))
            value=mul(ct[i],lv)
        else:
            y=mul(time[1023-i],sub(sub(mul(shi,K[j]),hi),mul(cell[1023-j],sub(K[i],K[j]))))
            m=mul(ct[1023-i],total(cu[1024-i:]))
            value=mul(ct[1023-i],add(hv0,mul(cu[1023-j],sub(V[i],V[j]))))
            missing=add(missing,mul(T[i],add(rho[h],mul(lam[h],sub(V[j],O[i])))))
        hi=add(hi,mul(cell[1023-i],K[i]))
        hv0=add(hv0,mul(cu[1023-i],V[i]))
        shi=add(shi,cell[1023-i])
        score=add(score,mul(F[i],y))
        bracket=add(bracket,mul(T[i],add(mul(m,rho[h]),mul(lam[h],sub(value,mul(m,O[i]))))))
    expected=dot(coins,[mul(hg[h],dot(F,Q)),mul(hg[h],mul(delta[h],score)),mul(hv[h],bracket),scale(missing,4096)])
    actual=ZERO
    for i in range(1024):
        kk,vv,bb,cc,R,S,SK,W,U,UV,qq,oo,dk,dv,dq,do=read(key[:,h,i].tobytes())
        actual=add(actual,dot([kk,vv,bb,cc,qq,oo],[add(dk,R),add(dv,W),sub(mul(kk,S),SK),sub(mul(vv,U),UV),dq,do]))
    c0=add(mul(mul(coins[2],mul(hv[h],rho[h])),total(field[4])),mul(scale(coins[3],4096),mul(rho[h],total(field[1]))))
    assert expected==add(actual,c0),('transpose',h)
print('matched two mirrors and all six scatter corrections on',len(hlist),'heads including 5-way KV boundaries, padded heads and diagonal choices')
# Check arbitrary field-valued endpoints of the cubic and address reductions.
for j in range(4):
    t=draws(b'row'+bytes([j]),16)
    bits=draws(b'address'+bytes([j]),10)
    data=draws(b'values'+bytes([j]),6)
    K,V,Q,O,ki,vi=data
    direct,carry=a.key_end(equ,k,data[:4])
    B,C=carry[2:]
    time=eq(t[:10]);head=eq(t[10:])
    coeff=[dot(eq(k[10:])[:40],z) for z in hs]
    direct0=[dot(eq(k[:10]),z) for z in field]
    x=flat([K,V,B,C,*([ZERO]*6),Q,O,scale(mul(coeff[1],direct0[6]),-1),mul(coeff[2],direct0[7]),
         mul(coeff[0],direct0[0]),scale(add(mul(coeff[2],direct0[4]),mul(coeff[3],direct0[1])),-1)])
    c1,c2,c3=[dot(a.times(head[:40],kh[:40]),z) for z in hs[1:]]
    z=flat([ki,vi,mul(c1,dot(time,field[2])),mul(c1,dot(time,field[3])),mul(c3,dot(time,field[1])),
            scale(mul(c2,dot(time,field[5])),-1),dot(a.eq(guard[:16]),a.eq(t)),total(head[40:]),*bits,*t[:10]])
    param=flat(carry+k[:10]+guard[16:])
    out=np.empty((2,2),'<u8')
    lib.evalCheckA(*args(x,z,param,out))
    assert pair(out[0])==direct and pair(out[1])==a.row_end(equ,k,carry,guard,t,[ki,vi,*bits])
print('matched four independent key and address extensions')
# Verify the control lanes and all read coefficients independent of terminal().
tree=a.Gate(p,p[6],p[9],a.bt.Terminal(seed,draws(b'roots',23),p[5],p[7]))
arg=a.Proof(tree,seed,g[:3],g,v,k,u,draws(b'ends',17))
goal,ctrl,pts,bands=spec=a.weights(seed,seed,arg)
assert len(ctrl)==93 and len(pts)==9 and len(bands)==8
role=eq(p[20:])
assert a.active(p)==total(eq(p[20:25])[:28])
tag,A,E,_=a.tags(seed)
raw=draws(b'raw',294)
x,t=draws(b'x',10),draws(b't',10)
mix=r.elements(seed+b'att linear',17)
amount,*rnd=r.elements(seed+b'att mix',27)
check=total([mul(amount,sub(tree.claim,add(mul(total(role[:60]),tree.z),total(role[60:])))),
    mul(amount,mul(tag,add(total(role[:20]),scale(total(role[50:60]),2)))),
    mul(amount,mul(A,sub(total(arg.amounts),total(role[45:50])))),
    mul(rnd[0],sub(tree.c.value,ONE)),scale(rnd[1],60<<20),dot(mix,arg.linear)])
assert goal==check
leaf=[]
for j in range(20):leaf.append(sub(mul(E,raw[248+j]),mul(A,raw[228+j])))
for j in range(20):leaf.append(add(mul(E,raw[248+j]),mul(A,raw[228+j])))
for j in range(10):leaf.append(scale(mul(A,raw[268+j]),-32768))
for j in range(10):leaf.append(mul(A,raw[268+j]))
assert dot(ctrl[:50],raw[228:278])==scale(mul(amount,dot(role[:60],leaf)),-1)
def prod(x,y):return dot(eq(x),eq(y))
def kv(h):return dot(eq(h)[:40],[eq(x[7:])[j//5] for j in range(40)])
def channel(h,b):return mul(prod(x[:7],b),kv(h))
def full(h,b,z):return mul(prod(x[:7],b),dot(eq(h)[:40],[mul(eq(x[7:])[j%8],z[j//8]) for j in range(40)]))
def linear(w0):
    return total([mul(prod(k[:10],t),dot(mix[:4],[mul(w0[184],channel(k[10:],g[:7])),mul(w0[185],channel(k[10:],p[:7])),
       full(k[10:],g[:7],w0[179:184]),full(k[10:],p[:7],w0[96:101])])),
       mul(prod(u[:10],t),dot(mix[4:16],[mul(w0[184],channel(u[10:],g[:7])),mul(w0[185],channel(u[10:],p[:7])),
        *[mul(w0[193],mul(prod(u[10:],x[:6]),eq(x[6:])[j])) for j in range(10)]])),
       mul(mix[16],mul(prod(v[10:20],t),mul(prod(v[:10],x),dot(eq(v[20:])[:20],w0[248:268]))))])
blank=spec[0],ctrl[:50]+[ZERO]*13+ctrl[63:],pts,bands
expect=add(linear(raw),mul(dot(ctrl[:50],raw[228:278]),mul(prod(p[:10],x),prod(p[10:20],t))))
assert a.terminal(seed,blank,x,t,raw)==expect
actual=a.terminal(seed,spec,x,t,raw)
for j in [*range(96,101),*range(179,186),193,*range(228,282)]:
    bad=raw[:]
    bad[j]=add(bad[j],ONE)
    assert a.terminal(seed,spec,x,t,bad)!=actual
print('matched the 60-role mask, virtual amounts and 17 authenticated reads, rejected 67 changed signed planes')
# Independent finite table of all causal pairs for the two sharing ratios.
# Small coefficients let this check use ordinary signed arithmetic, including transposition.
n=1024
ids=np.arange(n)
pos=np.minimum(ids,1023-ids)
row0=ids[:,None]
js=ids[None,:]
a0=rng.integers(-4,5,512)
b0=rng.integers(-5,6,n)
t0=rng.integers(-7,8,n)
def field0(y):return [(int(x)%a.low.P,0) for x in y]
M,U0=a.prefix(field0(b0),field0(a0),field0(t0))
ordinary=np.where(js<=row0-(row0>=512),a0[pos,None]*np.where(row0>=512,b0[None,::-1],b0[None,:]),0)
assert M==field0(ordinary.sum(1)) and U0==field0(t0@ordinary)
nmax=0
for ratio in [2,5]:
    for gid in range(8):
        # Repeat keys, force ties and allow all addresses on rows with q=0.
        kval=rng.integers(-10,11,n)
        vval=rng.integers(-2047,2048,n)
        for h in range(ratio):
            Q=rng.integers(-2047,2048,n)
            Q[::13]=0
            s0=np.where(js<=row0,Q[:,None]*kval[None,:],-(1<<38))
            P=s0.argmax(axis=-1) if h%2 else n-1-s0[:,::-1].argmax(axis=-1)
            peak=s0[ids,P]
            assert (P<=ids).all() and (peak==s0.max(1)).all()
            nmax+=int(((s0==peak[:,None]).sum(1)>1).sum())
            d=peak[:,None]-s0
            e=np.asarray(a.EX)[np.minimum(2307,d>>7)]
            denom=e.sum(1)
            numer=e@vval
            rounded=(2*numer+denom)//(2*denom)
            missing=(ids>=512)
            exchange=np.where((js==P[:,None])&missing[:,None],row0,js)
            use=js<=row0-(row0>=512)
            idx=np.take_along_axis(e,exchange,axis=1)*use
            assert np.array_equal(idx.sum(1)+missing*4096,denom)
            assert np.array_equal((idx*vval[exchange]).sum(1)+missing*4096*vval[P],numer)
            H=2*numer+denom-2*denom*rounded
            J=2*denom-1-H
            assert (H>=0).all() and (J>=0).all() and max(H.max(),J.max())<1<<23
            coeff=t0*Q
            mass,push=a.prefix(field0(b0),field0(a0),field0(coeff))
            bswap=a0[pos]*b0[1023-P]*missing
            direct=int(np.sum(t0[:,None]*ordinary*np.take_along_axis(d,exchange,axis=1)))
            trans=sub(sub(dot(mass,field0(coeff*kval[P])),dot(push,field0(kval))),scale(ONE,int(sum(coeff*bswap*(kval-kval[P])))))
            assert trans==(direct%a.low.P,0)
print('matched all causal keys in 1024 rows for both 2:1 and 5:1 query sharing,',nmax,'tied maxima')
ek=eq(k[:10])
for i in range(1024):
    index=[((i>>k)&1,0) for k in range(10)]
    for j in {0,i,min(1023,i+1),i//2,1023}:
        bits=[((j>>k)&1,0) for k in range(10)]
        choose,penalty=a.address(bits,index,ZERO,k[:10],guard[16:],ONE)
        assert (penalty==ZERO)==(j<=i) and choose==ek[j]
        if j:
            assert a.address(bits,index,ONE,k[:10],guard[16:],ONE)[1]!=ZERO
    bits=index[:]
    bits[i%10]=(2,0)
    assert a.address(bits,index,ZERO,k[:10],guard[16:],ONE)[1]!=ZERO
for den in (4096,4097,65536,4194303,4194304):
    for out in (-2047,-1,0,1,2047):
        x=out*den
        for numer in range(x-den//2-1,x-den//2+2):
            for num in (numer,numer+den):
                cand=(2*num+den)//(2*den)
                for q0 in (cand-1,cand,cand+1):
                    H=2*num+den-2*q0*den
                    J=2*den-1-H
                    assert (0<=H<2**23 and 0<=J<2**23)==(q0==cand)
print('checked hidden index membership and order, padded heads, nonbinary digits and both rounding boundaries')

def planes():
    import queries as q, hashlib, struct
    st=bytes(range(32))
    rows=[[(i,s) for i in range(294)] for s in range(24)]
    leaves=[hashlib.sha3_256(bytes([3,s,38,1])+b''.join(struct.pack('<QQ',i,s) for i in range(294))).digest() for s in range(24)]
    root=q.j.bind(st,leaves)
    for s,line in enumerate(rows):
        path=q.j.path(leaves,s)
        assert q.planeAbsorb(st,s,line,path)==root
        for i in (0,254,255,256,281,282,293):
            changed=line[:]
            changed[i]=(i+1,s)
            assert q.planeAbsorb(st,s,changed,path)!=root
        try:q.planeDigest(s,line[:-1])
        except AssertionError:pass
        else:raise AssertionError('truncated')
    print('matched 24 plane paths, rejected 168 edits and 24 truncations')
planes()

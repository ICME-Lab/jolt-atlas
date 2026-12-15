"""Independent masked head and clamp controls on the full index domains."""
import decision as hd
from decision import V,CAP,D,H,eq,dot,add,sub,scale,mul,ONE,ZERO,r,total,low
from itertools import product
import numpy as np
def decode(v,w,d):
    assert d.shape==(V,) and 0<=w<V and abs(v)<=CAP and d.min()>=0 and d.max()<1<<37
    z=v-(np.arange(V)<w).astype('i8')-d
    z[w]=v
    return z
def test(w):
    seed=H(w.to_bytes(4,'little'))
    spec=r.elements(seed+b'output',208)
    q=r.elements(seed+b'input',13)
    row=eq(spec[:10])
    tags=spec[10:]
    ix=eq(q)
    x=np.zeros(D,dtype='<i8')
    x[[0,1023,1024,2050,4096,D-1]]=[-2047,2047,1,1024,-1,2047]
    xv=total(scale(ix[i],int(a)) for i,a in enumerate(x) if a)
    v=CAP if w%2 else -100
    z=np.full(V,-CAP,dtype='<i8')
    if w>0:z[w-1]=v-1
    z[w]=v
    if w+1<V:z[w+1]=v
    z[-1]=v
    assert int(np.argmax(z))==w
    loss=v-(np.arange(V)<w).astype('i8')-z
    assert np.array_equal(z,decode(v,w,loss))
    loss[w]=(1<<37)-1
    assert np.array_equal(z,decode(v,w,loss))
    if v<CAP:assert not np.array_equal(z,decode(v+1,w,loss+(np.arange(V)!=w)))
    def check(block):
        # Directly weight every logit, with no factorization of the cutoff or the winner.
        return tuple(sum(int(a)*r0[k] for r0,a in zip(row,block))%low.P for k in (0,1))
    y=dot(tags,[check(z[i:i+1024]) for i in range(0,V,1024)])
    h=hd.Head((w,v),spec,y,q,xv)
    val,pub,bits=hd.weights(h,seed)
    rnd=r.elements(seed+b'vocabulary',32)
    A=eq(rnd[12:22])
    B=eq(rnd[22:])
    for i in set([0,1,319,320,1023,1024,201728,V-1,V,V+1,(1<<18)-1,w,max(0,w-1)]):
        for j in [0,1,3,4,31,32,35,36]:
            g,f=divmod(i,1024)
            p,b=divmod(j,4)
            t=g+256*b
            factors=[a[f if k<5 else t] for k,a in enumerate(pub)]
            words=[ZERO]*10
            words[p]=ONE
            ref=ZERO if i==w or i>=V else scale(mul(rnd[0],mul(tags[g],row[f])),1<<j)
            assert hd.cell(factors,bits,words)==ref,(w,i,j)
            words[p]=(2,0)
            fail=scale(mul(mul(A[f],B[t]),bits[p]),2)
            assert fail!=ZERO and hd.cell(factors,bits,words)==add(scale(ref,2),fail)
    for i,j in product((0,1,1023,1024,5119,5120,8191),range(22)):
        g,f=divmod(i,1024)
        t=256+8*j+g
        factors=[a[f if k<5 else t] for k,a in enumerate(pub)]
        ref=ZERO if i>=D else scale(mul(ix[i],rnd[1]),(1<<(j%11))*(1 if j<11 else -1))
        assert hd.cell(factors,bits,[ZERO]*9+[ONE])==ref
    # Direct expansion of every integer row through its independently produced gap.
    expected=total(mul(tags[g],check(loss[g*1024:(g+1)*1024])) for g in range(198))
    expected=sub(expected,scale(mul(tags[w//1024],row[w%1024]),int(loss[w])))
    assert val==add(mul(rnd[0],expected),mul(rnd[1],xv))
    # Non-Boolean point. Accumulate the public row contributions in block order.
    u,t=r.elements(seed+b'feature',10),r.elements(seed+b'time',10)
    fu,ft=eq(u),eq(t)
    words=r.elements(seed+b'planes',10)
    both=[mul(f0,g0) for f0,g0 in zip(row,fu)]
    full,cut=total(both),total(both[:320])
    first=ZERO
    for g,tag in enumerate(tags):
        v0=full if g<197 else cut
        if w//1024==g:v0=sub(v0,both[w%1024])
        for j in range(37):
            a=mul(mul(v0,tag),ft[g+(j%4)*256])
            first=add(first,mul(scale(a,1<<j),words[j//4]))
    second=ZERO
    for g in range(5):
        acc=dot(fu,ix[g*1024:(g+1)*1024])
        for j in range(22):
            a=mul(acc,ft[256+8*j+g])
            second=add(second,scale(mul(a,words[9]),(1<<(j%11))*(1 if j<11 else -1)))
    linear=add(mul(rnd[0],first),mul(rnd[1],second))
    testbit=mul(mul(dot(fu,A),dot(ft,B)),dot(bits,[mul(y,sub(y,ONE)) for y in words]))
    assert hd.terminal((val,pub,bits),u,t,words)==add(linear,testbit)
    assert hd.bind(seed,h.choice)!=hd.bind(seed,((w+1)%V,v))
    if v<CAP:assert hd.bind(seed,h.choice)!=hd.bind(seed,(w,v+1))
    if w:
        z[w-1]=v
        assert (v-(np.arange(V)<w).astype('i8')-z).min()==-1

for w in [0,1,1023,1024,201727,201728,202046,202047]:test(w)
for invalid in [(-1,0),(V,0),(0,-CAP-1),(V-1,CAP+1)]:
    try:hd.bind(bytes(32),invalid)
    except AssertionError:pass
    else:raise AssertionError(invalid)
print('eight complete 202048-way weighted checks including ties, negative outputs and extremal scores')
print('both sides of the partial block, all 22 input lanes, 37th bit, sign, padding, winner mask and nonbits')
print('inflated winner, earlier tied competitor, noncanonical ID and score rejected')
print('non-Boolean contractions of all ten planes matched block-wise gap and signed input sums')

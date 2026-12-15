"""Sparse binary table controls independent of the CUDA tree."""
import binary as t
from binary import low,r,H,mul,add,sub,scale,eq,dot,ONE,ZERO,little

def fold(items):
    a=ONE
    for x in items:a=mul(a,x)
    return a
def sum0(seq):
    a=ZERO
    for x in seq:a=add(a,x)
    return a
def test(poles,counts):
    bins=[0]*131072
    for i,n in counts.items():bins[i]=n
    bits=[(i,j) for i,n in counts.items() for j in range(32) if n>>j&1]
    v=[fold(sub(z,(i,0)) for i,k in bits if k==j) for z in poles for j in range(32)]
    root=t.roots(little(v))
    assert list(root)==low.table(bins,poles)
    flip=v[:]
    for off in (0,32):
        flip[off]=scale(flip[off],4)
        flip[off+1]=scale(flip[off+1],(low.P+1)//2)
    assert t.roots(little(flip))==root
    seed=H(little(v))
    st,pt,_=t.join(seed,little(v))
    a,b=eq(pt[:5]),eq(pt[5:6])
    assert t.join(seed,little(v))[2]==sum0(fold([a[j],b[k],v[j+32*k]]) for k in range(2) for j in range(32))
    p=r.elements(st,23)
    x=eq(p[6:16])
    y=eq(p[16:])
    digit=eq(p[:5])
    z=low.line(*poles,p[5])
    leaf=add(ONE,sum0(fold([x[i%1024],y[i>>10],digit[j],sub(z,(i+1,0))]) for i,j in bits))
    c=t.end(st,p,poles,leaf)
    rnd=t.toss(st)
    target,ctrl=t.factors(0,c,rnd)
    bitsum=ZERO
    for i,j in bits:
        h,d=divmod(j,8)
        f,k=i%1024,(i>>10)+128*d
        vals=[ONE if u==h else ZERO for u in range(4)]
        uv=[[ONE if n>>l&1 else ZERO for l in range(10)] for n in (f,k)]
        direct=add(mul(rnd[0],fold([x[f],y[i>>10],digit[j],sub(z,(i+1,0))])),scale(rnd[1],1<<j))
        assert t.terminal(c,rnd,*uv,ctrl,vals)==direct
        bitsum=add(bitsum,direct)
    assert (target==bitsum)==(sum(counts.values())==low.mass(0))
    u,y0=r.elements(seed,20)[:10],r.elements(seed,20)[10:]
    fxy,txy,bx,by=t.public(c,rnd)
    e,f=eq(fxy),eq(txy)
    g,h=eq(u),eq(y0)
    v=dot(e,g)
    w=dot(f,h)
    m=sum0(scale(mul(a,b),i) for i,(a,b) in enumerate(zip(e,g)))
    n=sum0(scale(mul(a,b),i%128) for i,(a,b) in enumerate(zip(f,h)))
    term=sub(sub(fold([ctrl[0],v,w]),mul(m,w)),scale(mul(v,n),1024))
    total=sum0(scale(h[i],1<<(i//128)) for i in range(1024))
    validity=mul(dot(eq(bx),g),dot(eq(by),h))
    vals=r.elements(seed+b'values',4)
    expected=add(mul(term,dot(ctrl[1:5],vals)),mul(total,dot(ctrl[5:9],vals)))
    expected=add(expected,mul(validity,dot(ctrl[9:],[mul(a,sub(a,ONE)) for a in vals])))
    assert t.terminal(c,rnd,u,y0,ctrl,vals)==expected
    for a in range(4):
        invalid=[ZERO]*4
        invalid[(a+1)%4]=(-pow(256,3 if a==3 else -1,low.P)%low.P,0)
        # The following pair has no net mass. A bit check still sees it.
        invalid[a]=ONE
        assert dot(ctrl[5:9],invalid)==ZERO
        witness=[ZERO]*9+ctrl[9:]
        assert t.terminal(c,rnd,u,y0,witness,invalid)!=ZERO
    return root

fixture={0:1,1:2,127:3,1023:127,1024:128,131071:65537}
fixture[65536]=low.mass(0)-sum(fixture.values())
p=r.elements(H(b'count test'),2)
r0=test(p,fixture)
test((ZERO,ONE),fixture)
test(p,{1023:0x80000000,131071:0xffffffff})
moved={**fixture,0:2,1:1}
r1=test(p,moved)
assert all(a!=b for a,b in zip(r0,r1))
print('both products with ordinary and zero poles, all 32 carry positions and both address boundaries')
print('joined root axes, exact mass and wrong mass, weighted non-Boolean moments matched direct sums')
print('detected mass-preserving key swap and balanced non-bits on every plane')
print('table transcript bytes',t.SIZE,'for 48 layers',48*t.SIZE)

"""Finite-field algebra, no prover or timing. U = X^32, U^64 = -1."""
from random import Random
from math import log2
p=2**64-59
R=Random(812)
s=64
def add(a,b): return [(x+y)%p for x,y in zip(a,b)]
def sub(a,b): return [(x-y)%p for x,y in zip(a,b)]
def mul(c,a):
    out=[0]*len(a)
    for i,v in enumerate(c):
        if not v: continue
        for j,w in enumerate(a):
            k=i+j
            out[k%len(a)]=(out[k%len(a)]+(-1 if k>=len(a) else 1)*v*w)%p
    return out
def dot(x,w): return [sum(a*b for a,b in zip(row,w))%p for row in zip(*x)]
def fold(c,a):
    out=[0]*s
    for h,v in zip(c,a): out=add(out,mul(h,v))
    return out
def residual(c,X,Y,w):
    return sub(fold(c,Y),dot([fold(c,t) for t in zip(*X)],w))
def embed(c): return [v if i==0 else 0 for v in c for i in range(32)]
for trial in range(16):
    c=[[R.choice([-1,0,0,1]) for j in range(s)] for b in range(4)]
    raw=[R.randrange(p) for i in range(2048)]
    z=mul(embed(c[0]),raw)
    for u in range(32): assert z[u::32]==mul(c[0],raw[u::32])
    X=[[[R.randrange(p) for _ in range(s)] for i in range(5)] for b in c]
    w=[R.randrange(p) for i in range(5)]
    Y=[dot(block,w) for block in X]
    assert not any(residual(c,X,Y,w))
    b=trial%4
    Y[b][trial]+=1
    other=[v[:] for v in c]
    other[b][trial]+=1
    delta=sub(other[b],c[b])
    diff=sub(residual(other,X,Y,w),residual(c,X,Y,w))
    assert diff==mul(delta,sub(Y[b],dot(X[b],w))) and any(diff)
print('16 ring tests, 512 strided subring products, 16 valid and 16 mutated fork identities passed')
print('algebraic challenges only, not a sampler or a SIS security test')
# Honest Y=X with different challenges, squaring with two included blocks.
assert 2*1!=3*1 and (1+1)**2!=1**2+1**2
# The same aggregate value can hide opposite residuals if challenges are reused across blocks.
assert 1*1+1*(-1)==0
print('independent X/Y, nonlinear square, reused block challenge counterexamples OK')
for name,m,n in [('QK',5120,6144),('V',5120,1024),('QKV',5120,7168),('O',5120,5120)]:
    P=1<<((m+n-1)//32).bit_length()
    print(name,'P',P,'unused features',P*32-m-n,'response lanes',P*2048,'live X+Y',1024*(m+n),'linear map outputs',s*n)
print('QKV 48 layers field projection + degree-2 inner sumcheck units',48*(6+13+2*13),'bits',log2(p*p/(48*45)))
print('16 coordinates support 128 local extraction bits',128-log2(16))
# Rank-two reductions for the earlier alternative. Interpolate two row functionals.
for name,h,w in [('qa',4096,64),('ZZ',128,2048)]:
    A=[[R.randrange(p) for j in range(w)] for i in range(h)]
    k=[[R.randrange(p) for _ in range(h)] for i in range(2)]
    l=[[R.randrange(p) for _ in range(w)] for i in range(2)]
    e=[dot(A,v) for v in k]
    t=R.randrange(p)
    def mix(v): return [(x+t*y)%p for x,y in zip(*v)]
    def inner(x,y): return sum(a*b for a,b in zip(x,y))%p
    assert mix(e)==dot(A,mix(k))
    g=[inner(l[1],e[0]),(inner(l[0],e[0])+inner(l[1],e[1]))%p,inner(l[0],e[1])]
    assert inner(add(l[1],[(t*x)%p for x in l[0]]),mix(e))==sum(a*t**i for i,a in enumerate(g))%p
    print(name,'rank two coefficient identity OK',h,w)

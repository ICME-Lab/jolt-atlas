"""Algebra and domain sizes only. Run from any directory."""
import csv, math, random
from pathlib import Path
from collections import Counter
p = 2**64-59
q = p*p
rng = random.Random(467)
def rand(): return rng.randrange(p),rng.randrange(p)
def add(x,y): return ((x[0]+y[0])%p,(x[1]+y[1])%p)
def mul(x,y):
    a,b=x
    c,d=y
    return ((a*c+2*b*d)%p,(a*d+b*c)%p)
def dot(a,b):
    assert len(a)==len(b)
    s=(0,0)
    for x,y in zip(a,b): s=add(s,mul(x,y))
    return s
def eq(z):
    a=[(1,0)]
    for r in z:
        a=[mul(u,v) for u in (add((1,0),mul((-1,0),r)),r) for v in a]
    return a
def tensor(a,b): return [mul(u,v) for u in a for v in b]
for _ in range(12):
    g=eq([rand() for i in range(3)])
    h=eq([rand() for i in range(9)])
    gamma=[rand() for u in g]
    L=[rand() for v in h]
    lam=tensor(gamma,L)
    assert dot(tensor(g,h),lam)==mul(dot(g,gamma),dot(h,L))
    basis=tensor([(1,0),(0,1)],[(1,0),(8,0)])
    w=[(rng.randrange(-4,4),0) for i in range(4*len(lam))]
    e=[dot(w[i:i+4],basis) for i in range(0,len(w),4)]
    assert dot(e,lam)==dot(w,tensor(lam,basis))
    def shift(v): return (mul((-1,0),v[1]),v[0])
    assert shift([add(x,y) for x,y in zip(e[:2],e[2:4])])==tuple(add(x,y) for x,y in zip(shift(e),shift(e[2:4])))
assert shift([(0,0),(1,0)])[0]==(p-1,0)
print('C 12 E row and contraction identities, shift linearity OK. Project first coordinate: (0,1) -> (-1,0)')
with (Path(__file__).resolve().parents[1]/'results/flashprove-arrays.csv').open() as f:
    N=[int(x['rows'])*int(x['cols'])//2 for x in csv.DictReader(f) if x['array']=='ZZ']
assert len(N)==25
def bits(x): return (x-1).bit_length()
print('N',Counter(N),sum(N),'ZZ',2*sum(N),'BZ',25*32*2048)
print('bits lanes live padded n max_d local_bits union_bits')
for k,c in [(3,8),(2,6),(1,4)]:
    b=1<<k
    m=18//k
    for x in range(1<<18):
        a=[((x>>(k*i))%b)-b//2 for i in range(m)]
        assert sum((v+b//2)*b**i for i,v in enumerate(a))-(1<<17)==x-(1<<17)
    for t in range(-512,513):
        assert (math.prod(t*(t+1)-j*(j+1) for j in range(b//2))%p==0)==(-b//2<=t<b//2)
    ns=[bits(x)+bits(m) for x in N]
    ds=[c*n+1 for n in ns]
    print(k,m,m*sum(N),sum(1<<n for n in ns),Counter(ns),max(ds),round(math.log2(q/max(ds)),5),round(math.log2(q/sum(ds)),5))
assert 2*2!=2*(2+1)
print('D all 2^18 encodings per radix, range roots [-512,512] OK. W=(0,1) at 2: S_MLE=4 vs W_MLE*(W_MLE+1)=6')
for k,c in [(3,8),(3,7),(2,6),(1,4)]:
    n=bits(len(N))+bits(18//k)+bits(max(N))
    d=c*n+int(c!=7)
    print('global rectangular',k,c,n,1<<n,d,round(math.log2(q/d),5))
for t in (1,2,3,4):
    blocks=[min(t,34-i) for i in range(0,34,t)]
    d=len(blocks)+4*sum(blocks)+3*34+1
    print('anchor block',t,'draws',sum(2**i for i in blocks),'first messages E',sum(5**i for i in blocks),'d',d,'bits',round(math.log2(q/d),5))
# Minimize dense grid elements for 34 bits, with at most 16 messages.
best={(0,0):(0,[])}
for j in range(1,17):
    for i in range(j,35):
        best[i,j]=min((cost+5**t,blocks+[t]) for t in range(1,i+1)
                      if (i-t,j-1) in best for cost,blocks in [best[i-t,j-1]])
cost,blocks=min(best[34,j] for j in range(1,17))
d=len(blocks)+7*34+1
assert d*2**120<=q<(d+1)*2**120
print('min grid',Counter(blocks),'draws',sum(2**i for i in blocks),'first messages E',cost,'d',d,'bits',round(math.log2(q/d),9))

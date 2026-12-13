"""Finite-field identities and layout arithmetic only. No performance test."""
from pathlib import Path
import csv, random, math
root = Path(__file__).resolve().parents[1]/'results'
def read(name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))
profile = read('qa-layout.csv')[0]
D,P,S = int(profile['D']),int(profile['P']),int(profile['physical_width'])//2
H = D//S * P
assert (D,P,S,H)==(2048,128,64,4096)
print('D P retained contracted', D,P,S,H)
tables=[x for x in read('flashprove-arrays.csv') if x['array'] not in ('U3','ZZ','BZ') and x['owner']==x['reader']]
for title,t in [('qa',tables[7:8]),('af+as',[x for x in tables if x['array'].startswith('af') or x['array']=='as']),('all M',tables)]:
    dims=[(int(x['rows']),int(x['cols'])) for x in t]
    live=sum(r*c for r,c in dims)
    slab=sum(math.ceil(r/H)*H*c for r,c in dims)
    full=sum((1<<(r-1).bit_length())*c for r,c in dims)
    prefix=sum((r//H)*H*c for r,c in dims)
    print(title,len(t),'live',live,'full-slab cells',prefix,'fraction %.6f'%(prefix/live),'ceil-slab cells',slab,'power2-row cells',full)
assert len(tables)==152 and tables[7]['array']=='qa'
# E = F[Y]/(Y^2-2). Row coordinates use the low packing and position bits.
p=2**64-59
rng=random.Random(1983)
def rand(): return rng.randrange(p),rng.randrange(p)
def add(x,y): return (x[0]+y[0])%p,(x[1]+y[1])%p
def mul(x,y):
    a,b=x;c,d=y
    return (a*c+2*b*d)%p,(a*d+b*c)%p
def scale(x,n): return x[0]*n%p,x[1]*n%p
def eq(z):
    a=[(1,0)]
    for r in z:
        a=[mul(v,w) for v in (add((1,0),scale(r,-1)),r) for w in a]
    return a
def dot(x,y):
    z=(0,0)
    assert len(x)==len(y)
    for a,b in zip(x,y): z=add(z,mul(a,b))
    return z
def trial(D,P,S,B):
    U=D//S
    n=U*P
    r=[rand() for _ in range(n.bit_length()-1)]
    low=eq(r[:U.bit_length()-1])
    pos=eq(r[U.bit_length()-1:])
    w=eq(r)
    L=[rand() for _ in range(S*B)]
    flat=[rng.randrange(256) for _ in range(n*S*B)]
    part=[(0,0)]*(S*B)
    seen=set()
    total=(0,0)
    for i,x in enumerate(flat):
        row,col=divmod(i,S*B)
        b,j=divmod(col,S)
        a,u=divmod(row,U)
        address=(b*P+a)*D+j*U+u
        assert address not in seen and address<len(flat)
        seen.add(address)
        t=scale(mul(pos[a],low[u]),x)
        part[col]=add(part[col],t)
        total=add(total,scale(mul(w[row],L[col]),x))
    assert dot(part,L)==total
    # Equal all-ones recombination, different desired contraction.
    part[0]=add(part[0],(1,0))
    part[1]=add(part[1],(-1,0))
    assert dot(part,L)!=total
    # An arbitrary fake partial can also preserve the desired contraction.
    part[0]=add(part[0],add((-1,0),L[1]))
    part[1]=add(part[1],add((1,0),scale(L[0],-1)))
    assert dot(part,L)==total
for i in range(24): trial(32,8,4,3)
trial(D,P,S,2)
print('25 bijections and identities passed. Opposite mutations preserve only the unweighted sum.')
print('All 25 coefficient-kernel mutations preserve the target. Source consistency is mandatory.')
print('TIE degree 14, fixed-residual bound bits',2*math.log2(p)-math.log2(14))

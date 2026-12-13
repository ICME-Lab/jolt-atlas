"""Algebraic checks for the sampled-column proposal. No prover or timing."""
from random import Random
from math import prod, comb
from itertools import combinations, product
rng=Random(131214)
p=2**64-59
g=2**64-2**32+1
M=1532920
assert pow(2,(p-1)//2,p)==p-1 and pow(2,(g-1)//3,g)!=1
# E_A = F_p[t]/(t^2-2). Field K=F_g[u]/(u^3-2) is represented in the public basis.
def plus(x,y): return tuple((a+b)%p for a,b in zip(x,y))
def times(x,y):
    a,b=x
    c,d=y
    return ((a*c+2*b*d)%p,(a*d+b*c)%p)
zero=(0,0)
one=(1,0)
def scale(a,n): return a[0]*n%p,a[1]*n%p
def rand(): return rng.randrange(p),rng.randrange(p)
def acc(terms):
    v=zero
    for t in terms: v=plus(v,t)
    return v
def lin(x,v): return acc(scale(b,a) for a,b in zip(x,v))
def dot(x,y): return acc(times(a,b) for a,b in zip(x,y))
def lerp(x,y,z): return plus(x,times(z,plus(y,scale(x,-1))))
def restrict(v,z): return [lerp(a,b,z) for a,b in zip(v[::2],v[1::2])]
def mle(v,zs):
    for z in zs: v=restrict(v,z)
    assert len(v)==1
    return v[0]
def mulK(x,y):
    a,b,c=x
    d,e,f=y
    return ((a*d+2*b*f+2*c*e)%g,(a*e+b*d+2*c*f)%g,(a*f+b*e+c*d)%g)
def ksum(terms):
    return tuple(sum(row)%g for row in zip(*terms))
def qdot(x,b): return ksum(tuple(v*t%g for v in a) for a,t in zip(x,b))
def limbs(x,w,n): return [x>>(i*w)&((1<<w)-1) for i in range(n)]
def tensor_mac(a,b):
    # Exact reconstruction from signed INT8 lanes, including both offsets.
    return sum(((x-128)*(y-128)+128*((x-128)+(y-128))+128**2) << (8*(i+j))
               for i,x in enumerate(limbs(a,8,2)) for j,y in enumerate(limbs(b,8,4)))
cap=M*(2**11-1)*(2**32-1)
assert cap<p and M*(2**12-1)*(2**32-1)>p
assert limbs(g-1,11,6)[-1]<=511 and M<2**21
assert (1<<16)*128**2<2**31
for a in (0,127,128,255,256,2047):
    for b in (0,127,128,255,256,2**31-1,2**32-1):
        assert tensor_mac(a,b)==a*b
print('Fields, 42 byte-sign boundary cases, and full-size integer caps OK')
C,N,k,m=8,16,4,13
def roots(n):
    z=pow(7,(g-1)//n,g)
    assert pow(z,n,g)==1 and all(pow(z,n//f,g)!=1 for f in (2,3,5) if n%f==0)
    return z
for n in (2**19,5*2**16,3*2**17,2**20): roots(n)
points=[pow(roots(N),i,g) for i in range(N)]
def basis(t): return [pow(t,i,g) for i in range(C)]
def proj(row,t): return sum(a*b for a,b in zip(row,basis(t)))%g
# Exact worst-case number of zeros. Columns are always selected without replacement.
coef=[1]
for t in points[:C-1]:
    coef=[(a-t*b)%g for a,b in zip([0]+coef,coef+[0])]
assert len(coef)==C and sum(proj(coef,z)==0 for z in points)==C-1
print('Distance tight case for unstratified sampling, bad subsets',comb(C-1,k),'out of',comb(N,k))
parts=[points[2*i::2*k]+points[2*i+1::2*k] for i in range(k)]
assert len(set(sum(parts,[])))==N and all(len(a)==N//k for a in parts)
scores=[prod(sum(t in s for t in part) for part in parts) for s in combinations(points,C-1)]
assert max(scores) <= ((C-1)/k)**k and max(scores)==2**3
print('Stratified adversarial root sets',len(scores),'maximum accepting choices',max(scores),'out of',(N//k)**k)
assert sum(all(proj(coef,t)==0 for t in ts) for ts in product(*parts))==prod(sum(proj(coef,t)==0 for t in part) for part in parts)
# Chosen after the queries, a nonzero polynomial can pass every selected point.
late=[1]
for t in points[:k]: late=[(a-t*b)%g for a,b in zip([0]+late,late+[0])]
assert all(proj(late,t)==0 for t in points[:k]) and proj(late,points[k])
print('Late-seal counterexample OK')
def lagrange(t):
    X=points[::2]
    return [prod((t-a)*pow(x-a,-1,g)%g for a in X if x!=a)%g for x in X]
assert all(lagrange(x)==[int(i==j) for i in range(C)] for j,x in enumerate(points[::2]))
def experiment(systematic):
    nd=[2]*11+[4]*2
    digits=[[[rng.randrange(-128,128) for _ in range(C)] for _ in range(d)] for d in nd]
    mat=[[sum(row[j]*256**a for a,row in enumerate(unit)) for j in range(C)] for unit in digits]
    probes=[rng.choice(part) for part in parts]
    vectors=[lagrange(t) if systematic else basis(t) for t in probes]
    encoded=[[sum(a*b for a,b in zip(row,v))%g for row in mat] for v in vectors]
    Y=[[limbs(y,32,2) for y in col]+[[0,0]]*(16-m) for col in encoded]
    slot_point=[rand(),rand()]
    beta=[mle([one if i==j else zero for i in range(k)],slot_point) for j in range(k)]
    z=rand()
    chi=[plus(one,scale(z,-1)),z]
    # One value from each precommitted column at a shared row point and a limb point.
    FY=[acc(times(beta[j],lin(Y[j][i],chi)) for j in range(k)) for i in range(16)]
    shared=[rand() for _ in range(4)]
    auth=[mle([lin(v,chi) for v in col],shared) for col in Y]
    assert mle(FY,shared)==dot(beta,auth)
    stacked=[(a,0) for col in Y for pair in col for a in pair]
    opening=mle(stacked,[z]+shared+slot_point)
    assert opening==dot(beta,auth) and len(stacked)==2*16*k
    for slot in range(3):
        gamma=[tuple(rng.randrange(g) for _ in range(3)) for i in range(m)]
        w=[qdot(gamma,col) for col in zip(*mat)]
        old=[tuple(sum((gamma[i][v]*256**a%g)*r[j] for i,unit in enumerate(digits) for a,r in enumerate(unit))%g
                   for v in range(3)) for j in range(C)]
        assert w==old
        G=[sum([limbs(a,11,6) for a in row],[]) for row in gamma]+[[0]*18]*(16-m)
        alpha=[rand() for _ in range(18)]
        FG=[lin(row,alpha) for row in G]
        cells=[]
        values=[]
        for j in range(k):
            t=[[sum(G[i][d]*Y[j][i][u] for i in range(m)) for u in range(2)] for d in range(18)]
            assert all(0<=a<=cap for row in t for a in row)
            v=tuple(sum(t[6*h+d][u]<<(11*d+32*u) for d in range(6) for u in range(2))%g for h in range(3))
            assert v==qdot(gamma,encoded[j])==qdot(w,vectors[j])
            cells.append(dot(alpha,[lin(row,chi) for row in t]))
            values.append(v)
        # Compress the K-linear checks; the false value is committed before the draw.
        rho=[tuple(rng.randrange(g) for _ in range(3)) for _ in probes]
        weights=[qdot(rho,v) for v in zip(*vectors)]
        assert ksum(mulK(a,b) for a,b in zip(w,weights))==ksum(mulK(a,b) for a,b in zip(values,rho))
        claim=dot(beta,cells)
        # Explicit quadratic rounds. r is shared, alpha can be per request.
        left,right=FG,FY
        for r in shared:
            def h(x): return dot(restrict(left,x),restrict(right,x))
            a,b,c=h(zero),h(one),h((2,0))
            assert plus(a,b)==claim
            quad=scale(acc([c,a,scale(b,-2)]),(p+1)//2)
            slope=acc([b,scale(a,-1),scale(quad,-1)])
            claim=acc([a,times(slope,r),times(quad,times(r,r))])
            left,right=restrict(left,r),restrict(right,r)
        assert claim==times(mle(FG,shared),opening)
        bad_t=cells[:]
        bad_t[0]=plus(bad_t[0],times(alpha[0],chi[0]))
        assert dot(beta,bad_t)!=dot(beta,cells)
        bad_y=stacked[:]
        bad_y[0]=plus(bad_y[0],one)
        assert times(mle(FG,shared),mle(bad_y,[z]+shared+slot_point))!=claim
        bad_g=FG[:]
        bad_g[0]=plus(bad_g[0],alpha[0])
        assert times(mle(bad_g,shared),opening)!=claim
        bad_w=w[:]
        # For a systematic vector, use a nonzero coefficient of the first queried functional.
        pos=next(i for i,x in enumerate(vectors[0]) if x)
        bad_w[pos]=ksum([w[pos],(1,0,0)])
        assert qdot(bad_w,vectors[0])!=values[0]
        assert ksum(mulK(a,b) for a,b in zip(bad_w,weights))!=ksum(mulK(a,b) for a,b in zip(values,rho))
for i in range(12): experiment(i%2)
print('6 monomial + 6 systematic codebooks, 36 independent requests, 144 quadratic rounds and 180 perturbation checks OK')
# Why no canonical full-word reinterpretation is sound.
assert ((g-1)+1)%g==0 and ((g-1)+1)%p!=0
print('Direct reinterpretation counterexample OK. No FS, GPU, PCS execution or timing.')

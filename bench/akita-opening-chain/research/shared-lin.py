"""Algebra only. Check FlashProve LIN in three base coordinates at Akita points."""
from random import Random

p = 2**64 - 59
rng = Random(4580)
F = lambda: rng.randrange(p)
Q = lambda: (F(), F())
def add(x,y):
    return ((x[0]+y[0])%p, (x[1]+y[1])%p)
def mul(x,y):
    a,b = x
    c,d = y
    return ((a*c+2*b*d)%p, (a*d+b*c)%p)
def dot(x,y):
    acc = (0,0)
    assert len(x) == len(y)
    for u,v in zip(x,y):
        acc = add(acc,mul(u,v))
    return acc
def eq(z):
    t = [(1,0)]
    for a,b in z:
        t = [mul(x,y) for x in [(1-a,-b),(a,b)] for y in t]
    return t
def lift(v):
    return [(x,0) for x in v]

tests = 0
for h,k,lo in [(6,3,1),(13,4,2),(32,5,3)]:
    for _ in range(16):
        M = [[F() for _ in range(2**k)] for _ in range(h)]
        requests = []
        for i in range(4):
            g = [[F() for _ in range(h)] for _ in range(3)]
            w = [[sum(a*b for a,b in zip(u,col))%p for col in zip(*M)] for u in g]
            requests.append((g,w))
        s = eq([Q() for _ in range(k)])
        omega = [dot(lift(row),s) for row in M]
        r = [Q() for _ in range((h-1).bit_length())]
        row = eq(r)[:h]
        # Open row tiles at the common local point, then weight their results.
        parts = []
        for a in range(0,h,2**lo):
            flat = [v for line in M[a:a+2**lo] for v in line]
            weights = [mul(u,v) for u in eq(r[:lo]) for v in s]
            parts.append(dot(lift(flat),weights[:len(flat)]))
        m = dot(parts,eq(r[lo:])[:len(parts)])
        assert m == dot(row,omega)
        assert m != dot(row,[add(omega[0],(1,0))]+omega[1:])
        for g,w in requests:
            rhs = [dot(lift(u),omega) for u in g]
            assert [dot(lift(u),s) for u in w] == rhs
            w[0][0] += 1
            w[1][0] -= 1
            bad = [dot(lift(u),s) for u in w]
            assert bad != rhs and add(*bad[:2]) == add(*rhs[:2])
            tests += 1
print('shared checks=48, request checks=',tests,'opposite errors cancel in unweighted sum only')
for h,k,j in [(59392,11,3),(3076096,18,13)]:
    n = 2**k
    print('rows',h,'cols',n,'cells',h*n,'row bits',(h-1).bit_length(),
          'U bytes',j*n*24,'w bytes',n*24,'omega bytes',h*16,
          'tiles at 28 bits',(h*n+2**28-1)//2**28)

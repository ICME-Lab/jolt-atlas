"""Independent acceptance check of published rows, including every tilted bound."""
from decimal import Decimal as D, localcontext, ROUND_CEILING, ROUND_FLOOR
from math import comb
from csv import DictReader
from pathlib import Path

out=Path(__file__).resolve().parents[2]/'results'/'walsh-rates'
def power(x,n):
    if not n:
        return D(1)
    z=power(x,n//2)
    return z*z*x if n%2 else z*z

def verify(a):
    k,U,b,d,f,z,r,s,w,c,t=map(lambda j:int(a[j]),
        'k bound b d free positions r s planes c tilt_num'.split())
    assert (2*c+1)**w>=2*U+1>(2*c-1)**w
    m,h=b.bit_length()-1,d.bit_length()-1
    assert 2**m==b and 2**h==d and f==sum(comb(m,j) for j in range(h,m+1))
    l=(k+f-1)//f
    assert z==l*b
    rad=[(1<<max(0,h-i.bit_count()))//2 for i in range(b)]
    M=max(c,max(rad))
    E=k*c*c+l*sum(a*a for a in rad)
    terms=[(r*z,M,E,z*M*M)]
    if s:
        N=(min(f,k)*c+sum(rad))//d
        assert N==int(a['cap1'])
        terms.append((s*z,N,min(b*E,z*d*d*N*N),z*d*d*N*N))
        def dist(m,r,s):
            return r+s if m==0 else min(dist(m-1,2*r,s),dist(m-1,r,2*s))
        assert dist(m,r,s)==int(a['D'])>=82
    else:
        assert comb(128,r)*2**r>=2**129
    assert M==int(a['cap0'])
    assert int(a['total'])==z*w*(m+r+s+(h>0))
    assert int(a['partial_B'])==16*128*z
    if 'sum_B' in a:
        y,layers=int(a['other']),int(a['layers'])
        assert 128*w*y*layers<=2**40
        assert int(a['sum_B'])==128*layers*(y*w*2+16*z)
        assert int(a['trim_B'])==128*layers*(y*w*2+16*(k+l*(b-f)))
    if t==0:
        assert sum(i*j for i,j,_,_ in terms)<32768
        return
    assert t>0
    with localcontext() as ctx:
        ctx.prec=65
        ctx.rounding=ROUND_FLOOR
        q=D(1)+D(t)/2**42
        low=power(q,32768)
        ctx.rounding=ROUND_CEILING
        high=D(2**177)
        for n,M,u,v in terms:
            moment=(power(q,M)+power(1/q,M))/2
            high*=power(1+(moment-1)*u/v,n)
        assert high<=low

for name in ('bounds','shapes'):
    rows=list(DictReader((out/(name+'.csv')).open()))
    for a in rows:
        verify(a)
    print(name,len(rows),'passed')

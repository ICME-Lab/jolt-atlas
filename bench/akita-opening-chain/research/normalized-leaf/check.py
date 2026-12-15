"""Normalized lookup leaves for all layer and site combinations. Controlled data."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations
import csv,sys

if not __debug__:raise RuntimeError("checks require assertions")
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'single-root'))
import check as f
rows=list(csv.DictReader((here.parents[1]/'results/virtual-low/sites.csv').open()))
assert len(rows)==408
P=f.P
m=lambda a,k:((a[0]*k)%P,(a[1]*k)%P)
def join(a,b):
    return (f.add(f.mul(a[0],b[1]),f.mul(a[1],b[0])),f.mul(a[1],b[1]))
def scale(a,c):return (m(a[0],c),m(a[1],c))
def tree(plain,norm,scales):
    checked=0
    while len(plain)>1:
        def parents(x):return list(map(join,x[::2],x[1::2]))
        plain,norm=parents(plain),parents(norm)
        scales=[a*b%P for a,b in zip(scales[::2],scales[1::2],strict=True)]
        for a,v,c in zip(plain,norm,scales,strict=True):
            assert c and scale(a,c)==v
            checked+=1
    return checked,plain[0],norm[0]
eq=f.eq(f.elements(b'I0245/aligned',9))
z=f.elements(b'I0245/pole',1)[0]
cases={}
lifts=defaultdict(dict)
words=Counter()
def sample(z):
    expected=correction=projected=f.ZERO
    denominators=[]
    plain,norm,scales=[],[],[]
    for j,row in enumerate(rows):
        op=row['site']
        l,k=int(row['layer']),int(row['shift'])
        t=1<<((28 if op in ('Q','K') else 17)-k)
        shifts=1<<(k-1)
        lifts[op][l]=t
        u=pow(t,-1,P)
        x=(j%3-1)*(j+1843)*2**k + ((j*24771077)%2**k)-shifts
        g,low=divmod(t*(x+shifts),2**17)
        words[low]+=1
        leaf=(f.ONE,f.sub(z,(low,0)))
        rest=f.sub(m(f.add(z,(g<<17,0)),u),(shifts,0))
        independent=((u,0),f.sub(rest,(x,0)))
        assert independent==scale(leaf,u)
        den=independent[1]
        expected=f.add(expected,f.mul(eq[j],den))
        correction=f.add(correction,f.mul(eq[j],rest))
        projected=f.add(projected,m(eq[j],x))
        plain.append(leaf)
        norm.append(independent)
        scales.append(u)
        denominators.append(den)
    assert f.sub(correction,expected)==projected
    assert f.add(projected,f.ONE)!=f.sub(correction,expected)
    assert f.dot(eq[:len(rows)],denominators)==f.sub(correction,projected)
    for _ in range(512-len(rows)):
        norm.append((f.ZERO,f.ONE))
        plain.append((f.ZERO,f.ONE))
        scales.append(1)
    return tree(plain,norm,scales)
steps,a,b=sample(z)
assert a[1]!=f.ZERO and b[1]!=f.ZERO and f.mul(a[0],b[1])==f.mul(b[0],a[1])
print('sites',len(rows),'padded',512,'joins',steps,'distinct low digits',len(words))
for pole in list(words)[:16]:
    n,x,y=sample((pole,0))
    assert n==steps and x[1]==y[1]==f.ZERO
print('poles preserved',16,'weighted endpoint and raw tree passed')
v,u=lifts['GR'],lifts['UR']
assert len(v)==len(u)==24 and v.keys()==u.keys()
rank2=[(i,j) for i,j in combinations(v,2) if (v[i]*u[j]-v[j]*u[i])%P]
assert rank2
i,j=rank2[0]
print('nonzero minors',len(rank2),'of',276,'first layers',i,j,'lifts',v[i],u[i],v[j],u[j])
print('additional dense bytes at 15 families',15*24*2**20*16)

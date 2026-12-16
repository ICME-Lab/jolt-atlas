"""Degree-64 and 128 roots. Exact arithmetic, no finite-field sampling."""
from pathlib import Path
import csv
from math import isqrt
import sys

root=Path(__file__).resolve().parents[2]/'results'
out=root/'weak-division'
out.mkdir(exist_ok=True)
P=2**64-59


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def save(name,data):
    with (out/(name+'.csv')).open('w') as f:
        wr=csv.DictWriter(f,data[0],lineterminator='\n')
        wr.writeheader()
        wr.writerows(data)


cases=read(Path(sys.argv[1]))
assert len(cases)==24
for k in (20,21):
    for r in read(root/f'swiglu-proof/plans-{k}.csv'):
        if r['stage']!='pair':continue
        tag=f"{r['early']}-{r['mode']}-{k}"
        data=[c for c in cases if c['case']==tag]
        keys='width ambient carrier positions blocks digits source_log rows pm1 pm2'.split()
        assert len(data)==2 and r['geometry']==' '.join('/'.join(d[key] for key in keys) for d in data)
for row in cases:
    assert int(row['carrier']) in (64,128)
    assert 2*(int(row['pm1'])+2*int(row['pm2']))==int(row['alpha_l1'])
    z=(2**(int(row['fold_digits'])*int(row['fold_log']))-1)*int(row['chunks'])
    assert z*sum(2**(j*int(row['source_log'])) for j in range(int(row['digits'])))==int(row['z_bound'])
save('profiles',cases)
C=max(int(d['alpha_l1']) for d in cases)
Z=max(int(d['z_bound']) for d in cases)
assert (C,Z)==(102,134479359)


def prime(q):
    return q>1 and all(q%i for i in range(2,isqrt(q)+1))


def admit(q):
    return q>32 and q%8==5 and prime(q)


def root_i(q):
    # For q=5 mod 8, 2 is a quadratic nonresidue. Verify the chosen root explicitly.
    a=pow(2,(q-1)//4,q)
    assert a*a%q==q-1
    return min(a,q-a)


grid=[]
for b in range(8,33):
    B=1<<b
    below=next(q for q in range(B-3,32,-8) if admit(q))
    above=next(q for q in range(B+5,2*B,8) if admit(q))
    methods=[('below',B,0,0,below),('above',B,0,0,above)]
    if b%2==0 and b>=16:
        r=isqrt(B)
        for k in range(5,r,8):
            q=B-k*(r-1)
            if admit(q):
                assert q==(r-k)*(r-1)+r
                methods.append(('stride',B,r,r-k,q))
                break
    for mode,scale,radix,stride,q in methods:
        xmax=(P-1-q*Z)//(C*q)
        assert q*(Z+C*xmax)<P<=q*(Z+C*(xmax+1))
        grid.append(dict(bits=b,rule=mode,target=B,radix=radix,stride=stride,
            q=q,sqrt_minus_one=root_i(q),relative_ppm=(q-B)*1e6/B,
            numerator_max=(P-1-q*Z)//C,max_integral_units=xmax,
            margin_24bit=P-q*(Z+C*2**23)))
save('divisors',grid)

# A nonzero ambiguity for *every* difference in each fixed shell.
bad=[]
for n,ones,twos in [(64,31,10),(128,31,0)]:
    c=[1]*ones+[2]*twos+[0]*(n-ones-twos)
    d=c[-1:]+c[:-1]
    a=[x-y for x,y in zip(c,d)]
    assert sum(a)%2==0 and a!=[0]*n
    q=1024
    U=pow(2,-1,P)
    m=[sum(a[:j+1])-sum(a[j+1:]) for j in range(n)]
    Z0=[v//2 for v in m]
    assert all(2*z==v and (z-v*U)%P==0 and q*z==v*512 for z,v in zip(Z0,m))
    assert q*U%P==512 and 512%q!=0
    bad.append(dict(carrier=n,ones=ones,twos=twos,divisor=q,numerator=512,
                    field_value=U,max_abs_product=max(map(abs,Z0))))
save('parity',bad)

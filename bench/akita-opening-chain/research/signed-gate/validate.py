"""Replay the exceptional row and the two signed certificates without BLAS."""
from pathlib import Path
import ctypes as ct
import csv,hashlib,sys,math
import numpy as np

data,out,lib=map(Path,sys.argv[1:])
def read(name):
    return list(csv.DictReader((out/name).open()))
f=ct.CDLL(str(lib.resolve())).rebuild
f.argtypes=[ct.c_int]+[ct.c_void_p]*6
f.restype=None
n,j=1024,3072
sha=hashlib.sha256()
def layer(k,t,count):
    z=np.fromfile(data/k,t,count=count,offset=27*count*np.dtype(t).itemsize)
    sha.update(z)
    return z.astype(np.int64)
pre,pg,pu=(layer(k,'<i4',n) for k in ['pre','pg','pu'])
g,u,d=(layer(k,'<i2',n*j) for k in ['g','u','d'])
d=d.reshape(n,j)[35]
ref=read('../ffn-gram/weights.csv')[27]
assert sha.hexdigest()==ref['hash']
assert all(0<=v.min() and v.max()<=8 for v in [pre,pg,pu]) and pre.max()<=3
g=g.reshape(j,n)*(2**pg)
u=u.reshape(j,n)*(2**pu)
x=[int(s) for s in (out/'residual.txt').read_text().splitlines()]
assert len(x)==n
den=1+math.isqrt(4295+4*sum(v*v for v in x))
r=2**28//den
h=[(w*int(c)*r+2**15)//2**16 for w,c in zip(x,2**pre,strict=True)]
assert sum((a*int(k))**2 for a,k in zip(h,8//(2**pre)))<=(2064*8)**2
tab=list(map(int,np.fromfile(data/'lookup','<i4')))
assert len(tab)==32769 and all(min(i,0)<=z<=max(i,0) for i,z in enumerate(tab,-16384))
raw=old=absolute=0
for i in range(j):
    def dot(v):return sum(int(t)*a for t,a in zip(v,h,strict=True))
    idx=(dot(g[i])+32)//64
    value=tab[idx+16384] if -16384<=idx<=16384 else max(idx,0)
    coeff=int(d[i])*dot(u[i])
    raw+=coeff*value
    absolute+=abs(coeff*value)
    old+=coeff*min(32768,value)
claimed=max(read('search.csv'),key=lambda t:abs(int(t['num'])))
assert [raw,absolute,old]==[int(claimed[k]) for k in ('num','abs_sum','capped')]
assert abs((raw+2**31)//2**32)>2**30
print('residual',raw,absolute,old)
g*=2**pre
u*=2**pre
assert max(abs(g).max(),abs(u).max())<2**24 and int(abs(d).max())<=32768
# One product of two matrix entries, a row weight and a coefficient
# occupies at most 24+24+15+29 magnitude bits. There are 4*3072 terms.
co=read('coefficients.csv')
hits=[]
for claim in read('signed.csv'):
    sign=int(claim['sign'])
    p=[r for r in co if int(r['sign'])==sign]
    assert sign in [-1,1] and [int(z['unit']) for z in p]==list(range(j))
    a,b=[np.array([int(z[k]) for z in p],np.int64) for k in ('a','b')]
    assert 0<min(a.min(),b.min()) and max(a.max(),b.max())<=2**29
    assert min(a*b)>=2**32 and int(claim['K'])==65536
    out0=np.zeros((n,n,2),np.uint64)
    assert all(v.flags.c_contiguous for v in (d,a,b,g,u,out0))
    f(sign,*(v.ctypes.data for v in (d,a,b,g,u,out0)))
    total=0
    for i in range(n):
        z=[int(x)+(int(y)<<64) for x,y in out0[i,i:]]
        total+=2*sum(v*v for v in z)-z[0]*z[0]
    assert total==int(claim['square'])
    peak=math.isqrt(total*2064**4)
    bound=(peak+2**23*int(ref['m1']))//2**24
    assert bound==int(claim['upper']) and peak==int(claim['scaled'])
    hits.append(sign*bound)
    print('direct',sign,total,bound)
lo,hi=sorted(hits)
a=(-2**31-2**28)*2**32-2**31
b=a+2**64-1
assert lo<=raw<=hi and a<=lo and hi<=b
assert max(hi-a,b-lo)<2**64-59
print('opposite endpoints',hi-a,b-lo,'slack',2**64-59-max(hi-a,b-lo))

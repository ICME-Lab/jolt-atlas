"""I0562. Enumerate every reachable root bin and verify both integer endpoints."""
import csv,hashlib,math,sys
from pathlib import Path
out=Path(sys.argv[1])
B=1<<16
L=0
last=64
parts=[]
def cut(h):return (h*h-4295+31)//32
def choose(h):
    z=128*h
    if z<B:return 0,h,z
    q=max((z-2)//(B-1),1)
    for k in (1,2,4,8):q|=q>>k
    c=(z-B+q-1)//(2*q)
    return (q+1)//2,c,B+(2*c+1)*q
def lowpair(D,x):
    if D<B:
        assert 0<=x<B and 0<=D-1-x<B
        return 0,0
    C=min(B,(D-B)//4095)
    width=B+4095*C
    T=D-width
    assert 0<=C<=B and 0<=T<=width
    v=int(x>=width)
    u=min(4095,(x-T*v)//C) if C else 0
    assert 0<=x-T*v-C*u<B and u<4096
    return C,T
for t in range(-1,15):
    m=0 if t<0 else 1<<t
    hsh=hashlib.sha256()
    sizes=[]
    coeff=set()
    start=L
    for c in (range(65,512) if t<0 else range(32768)):
        if t<0:
            val=c*128
            l,r=c,c+1
        else:
            val=B+(2*c+1)*(2*m-1)
            prev=max(1+65535*m-int(m==1),val-2*(2*m-1))
            l,r=prev//128+1,val//128+1
            if l>=r:continue
        assert l==last+1
        lo,hi=max(0,cut(l)),cut(r)
        assert L==lo and hi>lo
        d=hi-lo
        if m:assert 32<=d<=2**29
        assert 0<=lo<hi<2**43
        for x in (lo,hi-1):
            k=math.isqrt(32*x+4295)
            assert l<=k<r and choose(k)==(m,c,val)
        for x in (lo-1,hi):
            if x>=0:assert choose(math.isqrt(32*x+4295))!=(m,c,val)
        last=r-1
        L=hi
        C,T=lowpair(d,0)
        for x in (d-1,d//2,min(d-1,B),min(d-1,B+4095*C)):
            assert (C,T)==lowpair(d,x)
        sizes.append(d)
        coeff.add((C,T))
        hsh.update(f'{m} {c} {val} {lo} {hi} {C} {T}\n'.encode())
    parts.append(dict(m=m,start=start,end=L,rows=len(sizes),small=sum(x<B for x in sizes),
        width_min=min(sizes),width_max=max(sizes),pairs=len(coeff),sha256=hsh.hexdigest()))
assert last==(1+65535*32768)//128 and cut(last+1)==L
with (out/'directory.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,parts[0],lineterminator='\n')
    w.writeheader()
    w.writerows(parts)
print(len(parts),'total',sum(x['rows'] for x in parts),'small',sum(x['small'] for x in parts),
      'width_max',max(x['width_max'] for x in parts),'end',L)

"""I0611. Check the original table and every occupied denominator interval."""
import numpy as np
from pathlib import Path
from disclosure import B,base,save,head_cells,read,sha
import sys,math

reg=Path(sys.argv[1]).read_bytes()
assert sha(reg)=='230f4dcab02aade2c47d3e1c1ee207a33b20beba2b9504293439e0b59998109c'
start=len(b'Q3once24-reg-G\0')+64+2048+28*4*1024+2*28*2*128+2*1024*128
m=np.frombuffer(reg,'<i2',131072,start).astype('<i8')
delta=np.r_[4097,m[:-1]]-m
assert (delta>=0).all() and m[-1]==0 and np.all(1949*(delta-1)<=m)
save('increments',[dict(delta=int(k),count=len(m[delta==k]),minimum=m[delta==k].min(),
                        maximum=m[delta==k].max()) for k in np.unique(delta)])
dirs=read(base/'results/head-directory/directory.csv')
checks=[]
total=0
for k in range(16):
    q=2**k-1
    flag=int(k==0)
    if flag:
        root0=np.arange(65,512,dtype='<i8')
        root1=root0+1
        b=root0*0
    else:
        b=np.arange(32768,dtype='<i8')
        d=B+q*(2*b+1)
        root0=(np.maximum(d-2*q+1,(q+1)//2*(B-1)+1)+127)//128
        root1=d//128+1
        b,root0,root1=[u[root0<root1] for u in (b,root0,root1)]
    lo=np.maximum(0,(root0*root0-4295+31)//32)
    hi=(root1*root1-4295+31)//32
    assert int(lo[0])==total and np.all(hi[:-1]==lo[1:]) and np.all(hi>lo)
    ref=dirs[k]
    total=int(hi[-1])
    assert list(map(int,(ref['m'],ref['rows'],ref['start'],ref['end'])))==[0 if flag else 2**(k-1),len(lo),lo[0],total]
    observed=[]
    for S in (lo,hi-1):
        h,q0,c,l,u=head_cells(S)
        assert np.array_equal(lo,l) and np.array_equal(hi,u+1)
        assert np.all(q0==q) and (np.array_equal(c,b) if k else np.array_equal(c,h))
        A=32*S+4295-h*h
        C=2*h-A
        H=A+C
        z=64*H
        L=128*H-((q+1-flag)*65535+2*(1-flag))
        U=(q+1)*65535+1-flag-z
        r=(1-flag)*(65536-z)+q*(2*b+1-flag)
        words=[v for a in (A,C,L,U) for v in (a%65536,a//65536)]+[b,r,2*q-1+flag-r]
        assert len(words)==11 and all(i.min()>=0 and i.max()<65536 for i in words)
        bits=[k>>j&1 for j in range(4)]
        assert math.prod(1+(2**(1<<j)-1)*a for j,a in enumerate(bits))==q+1
        assert math.prod(1-a for a in bits)==flag and np.all(b*flag==0)
        assert np.all(H**2+4*A==128*S+17180)
        denom=128*h if not k else B+q*(2*b+1)
        assert np.all(z+r==denom) and np.all(2*(denom//2)==denom-1+flag)
        observed.append(np.stack(words).astype('<u2'))
    checks.append(dict(k=k,intervals=len(lo),lower=int(lo[0]),upper=total,
        largest=int((hi-lo).max()),sha256=sha(np.stack(observed).tobytes())))
assert total==8795825637226 and sum(a['intervals'] for a in checks)==180416
save('intervals',checks)
# Last product group shrinks when the number of words drops to 960.
rows=[]
for n in (16,32,64,128,256,512,1024):
    g=2**27//(1024*n)
    for label,r,t in (('original',1021,451),('guard',937,451),
                      ('packed_rows',946,462),('separate_rows',952,469)):
        heights=[1<<(min(r-u,g)-1).bit_length() for u in range(0,r,g)]
        rows.append(dict(N=n,variant=label,range_active=r,trace_active=t,groups=len(heights),
            padded_range=sum(heights),range_leaves=n*1024*sum(heights),
            padded_trace=1<<(t-1).bit_length(),trace_signed_bytes=n*1024*t*2))
save('shapes',rows)
print(total,sum(a['intervals'] for a in checks),max(a['largest'] for a in checks))

"""Check one period at every active CUDA fold height and the full causal bijection."""
import numpy as np

def column(i,n):
    q=n>>20
    return (i&-int(8*q))|((i&(q-1))<<3)|((i>>(q.bit_length()-1))&7)

def row(i,n):
    q=n>>20
    return (i&-int(8*q))|((i&7)*q)|((i>>3)&(q-1))

def vec(i,w,s):
    return (i&~7)*w+8*s+(i&7)

def test_stripes():
    cases=0
    for e in range(23,30):
        n=1<<e
        for w in [1,2]:
            for k in [2,4,8]:
                m=n//k
                span=8*(m>>20)
                i=np.arange(2*span)
                for start in (0,m-2*span):
                    j=i+start
                    x=column(j,m)
                    assert np.array_equal(row(x,m),j)
                    assert np.array_equal(row(column(k*j,n),n),k*j)
                    for b in range(k):
                        for f in range(w):
                            assert np.array_equal(vec(x,w*k,w*b+f),vec(column(k*j+b,n),w,f))
                    if n//2>=1<<23:
                        for b in range(k//2):
                            assert np.array_equal(vec(x,k//2*w,b*w),
                                                  vec(column(k//2*j+b,n//2),w,0))
                    cases+=1
    # Weighted suffix j uses m=2^(d-j-1). The high factor must stay fixed.
    for d in range(1,30):
        for j in range(d):
            m=1<<(d-j-1)
            bits=d//2-j-1
            if m>=1<<20 and bits>=0:
                assert m>>17 <= 1<<bits
    return cases

def test_gap():
    t,k=np.tril_indices(1024)
    tail=(t<512)&(k==t)
    a=np.where(t>=512,t-512,511-t)
    b=np.where(t>=512,k,1023-k)
    pos=np.where(tail,512*1024+t,a*1024+b)
    assert np.array_equal(np.sort(pos),np.arange(len(pos)))
    mirror=b>a+512
    i=np.where(tail,pos-512*1024,np.where(mirror,511-a,a+512))
    j=np.where(tail,pos-512*1024,np.where(mirror,1023-b,b))
    assert np.array_equal(i,t) and np.array_equal(j,k)
    assert np.all((pos[~tail]&31)==np.where(t[~tail]>=512,k[~tail]&31,31-(k[~tail]&31)))
    return len(pos)

if __name__=="__main__":
    print('two periods per boundary',test_stripes())
    print('distinct causal keys per head',test_gap())

"""I0458. Signed Frobenius bounds. Fitting uses no input residual."""
from row import *

K=65536
def coeff(z):
    a=np.floor(z*K+.5).astype(np.int64)
    b=(K*K+a-1)//a
    assert a.min()>0 and b.min()>0 and max(a.max(),b.max())<=2**29
    assert (a*b>=K*K).all()
    return a,b

def choose(sign):
    z=np.linalg.norm(A,axis=1)/np.linalg.norm(B,axis=1)
    rows=[]
    for k in range(17):
        a=matrix(sign,np.log2(z))
        rows.append(dict(sign=sign,step=k,estimate=scale(np.linalg.norm(a))))
        if k==16:break
        u=((B@a)*B).sum(1)
        g=((A@a)*A).sum(1)
        assert np.minimum(u,g).min()>0
        # Damped stationary condition for tr(A^2).
        z=np.sqrt(z*np.sqrt(g/u)).clip(2**-12,2**8)
    return coeff(z),rows

def exact(V,Y,q):
    # Each signed matrix is a sum of exact, integer-valued, binary64
    # matrix products. Accumulate the shifted pieces in Python integers.
    bits=52-(j*int(abs(V).max())).bit_length()
    assert bits>=8 and Y.dtype==np.int64 and int(abs(Y).max())<2**62
    m=1<<bits
    level=1
    s=np.zeros((n,n),object)
    v=V.T.astype(float)
    y=Y
    while True:
        small=int(abs(y).max())<m
        digit=y if small else y&(m-1)
        assert j*int(abs(V).max())*int(abs(digit).max())<2**53
        part=(v@digit.astype(float)).astype(np.int64)
        s+=level*part.astype(object)
        if small:break
        y=y>>bits
        level*=m
    assert np.array_equal(s[np.ix_(q,q)],V[:,q].T.astype(object)@Y[:,q].astype(object))
    return s

def certificate(sign,a,b):
    d=abs(D)
    maxv=max(int(abs(U).max()),int(abs(G).max()))
    assert maxv*(max(int(a.max()),int(b.max()))+K)*int(d.max())<2**62
    q=np.array([0,5,35,78,511,683,772,871,1001,1023])
    H=exact(U,(a*d)[:,None]*U+(sign*K*D)[:,None]*G,q)
    H+=exact(G,(b*d)[:,None]*G+(sign*K*D)[:,None]*U,q)
    assert np.array_equal(H,H.T)
    f=int((H*H).sum())
    peak=math.isqrt(L**4*f)
    answer=(peak+128*K*bound)//(256*K)
    return dict(sign=sign,K=K,amin=a.min(),amax=a.max(),bmin=b.min(),bmax=b.max(),
                square=f,scaled=peak,upper=answer,quotient=(sign*answer+2**31)//2**32,
                hash=hashlib.sha256(np.stack((a,b)).astype('<i8')).hexdigest())

if __name__=='__main__':
    points,steps,fit=[],[],[]
    for sign in [-1,1]:
        (a,b),rows=choose(sign)
        steps.extend(rows)
        fit.extend(dict(sign=sign,unit=i,a=x,b=y) for i,(x,y) in enumerate(zip(a,b,strict=True)))
        r=certificate(sign,a,b)
        points.append(r)
        print(r,flush=True)
    lo,hi=[p['quotient'] for p in points]
    l=lo*2**32-2**31
    h=hi*2**32+2**31-1
    p=2**64-59
    assert -points[0]['upper']>=l and points[1]['upper']<=h and h-l<p
    assert 0<=hi-lo<2**32
    print(lo,hi,'offset',lo+2**31,'endpoints',l,h,'slack',p-(h-l))
    save('steps.csv',steps)
    save('coefficients.csv',fit)
    save('signed.csv',points)

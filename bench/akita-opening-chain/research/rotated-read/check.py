"""I0242. Pinned rotary tables, real projection challenges and bounded test products."""
import hashlib,struct,sys
from pathlib import Path
import numpy as np
import torch
from integer_model import Parameters,IntegerModel
from integer_model.arithmetic import rounded_quotient

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'maverick-products'))
import boundary as b
r=b.r
P=r.P
def scale(v,n):return (v[0]*n%P,v[1]*n%P)
def inverse(v):
    x,y=v
    return scale((x,-y),pow((x*x-2*y*y)%P,-1,P))
def dot(v,values):
    a=z=0
    for (x,y),u in zip(v,values,strict=True):
        a+=x*int(u)
        z+=y*int(u)
    return (a%P,z%P)
if not __debug__:raise RuntimeError("checks require assertions")
torch.set_num_threads(1)
pub=here.parents[1]/'results/maverick-products/h100'
sha={k:h for h,k in map(str.split,(pub/'inputs.sha256').read_text().splitlines())}
for k in ['policy.txt','KL.bin']:
    assert hashlib.sha256(Path(k).read_bytes()).hexdigest()==sha[k]
b.bind(bytes.fromhex((pub/'pin.txt').read_text()))
p=Parameters.read('policy.txt')
model=IntegerModel(p,None,'cpu')
assert (p.T,p.dh,p.d,p.dq,p.dkv,p.cs,p.L)==(1024,128,5120,5120,1024,12,48)
C=model.tables.cos.numpy()
S=model.tables.sin.numpy()
H=C*C+S*S
assert 0<H.min() and H.max()<P and max(abs(C).max(),abs(S).max())<=4096
def div(arr):
    return [int(n)*pow(int(h),-1,P)%P for n,h in zip(arr.flat,H.flat,strict=True)]
K,J=div(C),div(S)
blob=b''.join(struct.pack('<QQ',c,s) for c,s in zip(K,J,strict=True))
print('public pairs',C.size,'determinant min max unique',int(H.min()),int(H.max()),len(np.unique(H)))
print('inverse table bytes',len(blob),'sha256',hashlib.sha256(blob).hexdigest())
scales=[(i,k.rp,k.kq,k.kk) for i,k in enumerate(p.layers)]
assert {rp for _,rp,_,_ in scales}=={0,1}
assert all(1<=min(q,k)<=max(q,k)<=28 for _,_,q,k in scales)
print('rope layers',sum(rp for _,rp,_,_ in scales),'q shifts',sorted({q for _,_,q,_ in scales}),
      'k shifts',sorted({k for _,_,_,k in scales}))
# One head, all time and frequency entries for both matrices of every layer.
rng=np.random.default_rng(242)
cases=set()
count=0
for i,rp,q,k in scales:
    for shift in (q,k):
        W=1<<shift
        bound=min(42928701440,(32638*W)//8192)
        x=rng.integers(-bound,bound+1,(p.T,p.dh),dtype=np.int64)
        z=model._rotary(torch.from_numpy(x),i,0)
        y=rounded_quotient(z,shift)
        u=(z+W//2)%W
        assert -32768<=int(y.min()) and int(y.max())<=32639
        back=(y*W+u-W//2).numpy()
        v,w=back[:,0::2],back[:,1::2]
        c,s,h=(C,S,H) if rp else (4096,0,4096**2)
        assert np.array_equal(c*v+s*w,h*x[:,0::2])
        assert np.array_equal(c*w-s*v,h*x[:,1::2])
        count+=x.size
        # Check one full dual contraction in each mode in the actual quadratic extension.
        if rp in cases:continue
        cases.add(rp)
        ab=r.eq(b.rowpoint())[:128]
        time=r.eq(r.elements(r.domain(0)+b"time",10))
        lhs=r.dot(time,[dot(ab,row) for row in x])
        a,d=ab[::2],ab[1::2]
        k0,k1=(K,J) if rp else ([pow(4096,-1,P)]*C.size,[0]*C.size)
        result=r.ZERO
        for m,(u0,u1,kc,ks) in enumerate(zip(v.flat,w.flat,k0,k1,strict=True)):
            t,j=divmod(m,64)
            f=r.sub(scale(a[j],kc),scale(d[j],ks))
            g=r.add(scale(a[j],ks),scale(d[j],kc))
            term=r.add(scale(f,int(u0)),scale(g,int(u1)))
            result=r.add(result,r.mul(time[t],term))
            if m==17321:
                assert r.mul(time[t],f)!=r.ZERO and r.mul(time[t],g)!=r.ZERO
        assert lhs==result
        print('dual contraction rp',rp,r.hash256(r.little([result])).hex())
assert len(cases)==2
for shift in set(n for _,_,q,k in scales for n in [q,k]):
    W=1<<shift
    z=torch.tensor([a*W-W//2+i for a in [-32767,-1,0,1,32639] for i in [-1,0,1]],dtype=torch.int64)
    assert rounded_quotient(z,shift).tolist()==[a+i for a in [-32767,-1,0,1,32639] for i in [-1,0,0]]
print('synthetic scalar products',count,'all rounded and recovered')
# Off-grid division does not commute with multilinear extension.
pt=r.elements(r.domain(0)+b'rotary-grid',16)
weights=r.eq(pt)
c,s,h=[dot(weights,seq.flat) for seq in [C,S,H]]
a,d=dot(weights,K),dot(weights,J)
naive=r.add(r.mul(c,c),r.mul(s,s))
for denom in [naive,h]:
    inv=inverse(denom)
    assert (a,d)!=(r.mul(c,inv),r.mul(s,inv))
print('both off-grid divisions differ, inverse extension',r.hash256(r.little([a,d])).hex())
n=p.T*24*p.L*(p.dq+p.dkv)
remainders=sum(p.dq*q+p.dkv*k for _,_,q,k in scales)*p.T*24//8
print('24 slots scalar QK count',n,'raw i64 bytes',8*n,'16-bit wide bytes',2*n,'packed remainder bytes',remainders)

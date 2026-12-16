"""I0533. Local Up and Down errors at fixed raw Gate addresses."""
import sys, math, ctypes as ct, hashlib, struct
from pathlib import Path
import numpy as np
folder=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(folder/d) for d in ('raw-head','folded-prefix')]
import bounds
import registered as reg
root,model,work,out=map(Path,sys.argv[1:])
stage=ct.CDLL(str(work.parent/'prefix-history/stage.dylib')).apply
stage.argtypes=[ct.c_int64]*3+[ct.c_void_p]*3
stage.restype=None
get=bounds.model(model)
n=1024
P=2**64-59
def cases():
    for u,d,f in [(8,8,6),(9,9,6),(9,10,7),(10,10,8),(10,12,8),(12,12,8),(12,12,10)]:
        yield u,d,f,0,0
    for u,d,f in [(7,8,4),(8,8,5),(9,9,5),(9,10,6),(10,10,7)]:
        yield u,d,f,3,1
    for u,d,f in [(6,6,4),(7,7,4),(8,8,4),(9,9,4),(9,9,6)]:
        yield u,d,f,3,2
        yield u,d,f,2,3
    for u,d,f in [(7,7,6),(8,8,6),(8,10,6),(10,10,6)]:
        yield u,d,f,2,2
def states():
    here=root/'p1001'
    p,r=struct.unpack_from('<II',(here/'request').read_bytes())
    assert p+r-1==n
    raw=np.memmap(here/'hints','<i2','r')
    x=raw[:n*n].astype('<i8').reshape(n,n)
    raw=raw[n*n:]
    for l in range(28):
        for j in range(6):
            if j==5: yield l,x
            q,raw,_=bounds.tensor(raw,n*n)
            if j>=4:x+=q
    assert len(raw)==2*r
def direction(x,h):
    data=np.ascontiguousarray(x<<32,dtype='<i8')
    H=np.empty((n,n),'<i4')
    t=np.empty((n,22),'<i8')
    stage(20,h,n,data.ctypes.data,H.ctypes.data,t.ctypes.data)
    assert not t[:,14].any()
    return H.astype(float)
def peak(x):return int(abs(x).max())
def product(a,w):
    # Inclusive bound on every absolute partial sum, or split the first operand.
    if min(peak(a)*int(abs(w).sum(axis=1).max()),peak(w)*int(abs(a).sum(axis=1).max()))<2**53:
        return a@w.T
    hi=np.floor(a/(1<<22))
    lo=a-(1<<22)*hi
    assert max(peak(hi),peak(lo))*int(abs(w).sum(axis=1).max())<2**53
    x=hi@w.T
    y=lo@w.T
    assert (peak(x)<<22)+peak(y)<1<<63
    return (x.astype('<i8')<<22)+y.astype('<i8')
def digits(w,b,s,L):
    z=np.floor(np.ldexp(w,b+s*L)+.5)
    assert peak(z)<1<<30
    seq=[]
    for _ in range(L):
        t=np.floor((z+(1<<(s-1)))/(1<<s))
        e=z-(1<<s)*t
        assert e.min()>=-(1<<(s-1)) and e.max()<(1<<(s-1))
        seq.append(e)
        z=t
    return [z]+seq[::-1]
def bits(x):return max(int(x.max()),-int(x.min())-1).bit_length()+1
def bound(a,b):
    # Use exact dot products of absolute values. Split the long integer.
    k=25
    assert int(abs(a).sum(axis=1).max())*max(int(b.max())>>k,1<<k)<1<<53
    hi=abs(a)@(b>>k).astype(float)
    lo=abs(a)@(b%(1<<k)).astype(float)
    return [(int(x)<<k)+int(y) for x,y in zip(hi,lo)]
def audit(l,G,H,U,D,F,res):
    # Directly contract the digits in reverse order at a single integer endpoint.
    i,o=(89*l+731)%n,(31*l+177)%n
    m=len(U)
    n0=0
    for j in range(m):
        up=U[j]@H[i]
        for k in range(m-j):
            a=up*F[m-1-j-k][i]
            assert peak(a)<1<<53
            n0+=sum(int(x)*int(y) for x,y in zip(a,D[k][o]))
    assert int(res[i,o])==n0
def result(l,H,A,W,G,ideal,truth,u,d,f,s,L):
    U,D=digits(A,u,s,L),digits(W,d,s,L)
    F=[np.floor(np.ldexp(ideal,f+i*s)+.5) for i in range(L+1)]
    S=[product(H,b) for b in U]
    val=np.zeros((n,n),'<i8')
    top=[0]*n
    upcap=[reg.envelope(b,8) for b in U]
    for k,b in enumerate(D):
        a=np.zeros_like(G)
        vmax=np.zeros(3072,'<i8')
        for j in range(L+1-k):
            i=L-j-k
            assert peak(S[j])*peak(F[i])+peak(a)<1<<53
            a+=S[j]*F[i]
            q=1<<(18-f-s*i)
            assert int(Gmax.max())<2**62
            M=(Gmax+q//2)//q
            assert int(upcap[j].max())*int(M.max())+int(vmax.max())<1<<63
            vmax+=M*upcap[j]
        top=[x+y for x,y in zip(top,bound(b,vmax))]
        t=product(a,b)
        assert peak(val)+peak(t)<1<<63
        val+=t.astype('<i8')
    audit(l,G,H,U,D,F,val)
    e=8+u+d+f+s*L-10
    r=np.ldexp(val.astype(float),-e)-truth
    norm=float(np.square(truth).sum())
    t=float(np.square(r).sum())
    h=hashlib.sha256(val).hexdigest()
    return dict(layer=l,E=e,u=u,d=d,f=f,s=s,L=L,sites=val.size,ref=norm,sse=t,
        relative=math.sqrt(t/norm),worst=float(abs(r).max()),peak=peak(val),cap=max(top),
        miss=sum(int(x>P-(1<<60)-1) for x in top),base_up=bits(U[0]),base_down=bits(D[0]),digest=h)
def summary(data):
    out0=[]
    for key in dict.fromkeys((r['E'],r['u'],r['d'],r['f'],r['s'],r['L']) for r in data):
        group=[r for r in data if (r['E'],r['u'],r['d'],r['f'],r['s'],r['L'])==key]
        assert len(group)==28
        N=sum(t['sites'] for t in group)
        total=sum(t['sse'] for t in group)
        norm=sum(t['ref'] for t in group)
        out0.append(dict(zip(('E','u','d','f','s','L'),key))|dict(sites=N,rms=math.sqrt(total/N),
            relative=math.sqrt(total/norm),median=float(np.median([t['relative'] for t in group])),
            largest=max(t['relative'] for t in group),worst=max(t['worst'] for t in group),
            layer=max(group,key=lambda t:t['relative'])['layer'],cap=max(t['cap'] for t in group),
            miss=sum(t['miss'] for t in group),up=max(t['base_up'] for t in group),
            down=max(t['base_down'] for t in group)))
    return sorted(out0,key=lambda r:(r['E'],r['L'],r['s']))
data=[]
inputs=[]
for l,x in states():
    H=direction(x,8)
    gain=get(l,'post_attention_layernorm')
    A=get(l,'mlp.up_proj')*gain
    W=get(l,'mlp.down_proj')
    gate=reg.pack(get(l,'mlp.gate_proj')*gain,10)[0]
    Gmax=reg.envelope(gate,8)
    G=product(H,gate.astype(float))*(2.**-18)
    ideal=G/(1+np.exp(np.clip(-G,-16,16)))
    ideal[G < -16]=0
    ideal[G > 16]=G[G>16]
    truth=((H@A.T)*ideal)@W.T*4
    inputs.append(dict(layer=l,H=hashlib.sha256(H.astype('<i4')).hexdigest(),
        gate=hashlib.sha256((G*(1<<18)).astype('<i8')).hexdigest(),
        address=int(np.ldexp(abs(G).max(),18)),tail=int((abs(G)>16).sum()),
        peak=float(abs(truth).max()),rms=float(np.sqrt(np.mean(truth**2)))))
    for args in cases():data.append(result(l,H,A,W,G,ideal,truth,*args))
    reg.save(out,'layers',data)
    reg.save(out,'inputs',inputs)
    print('layer',l,'rows',len(data),flush=True)
reg.save(out,'summary',summary(data))

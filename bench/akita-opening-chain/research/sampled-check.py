"""Run inside data/. prep and verify stay local. Only materialize and attach run on the GPU host."""
import hashlib, mmap, struct, sys
from hashlib import shake_128, shake_256
from pathlib import Path

P=2**64-59
G=2**64-2**32+1
C=2**18
M=1532920
def sha(b):return hashlib.sha256(b).digest()
def pair(x,y):return struct.pack("<II",x,y)
def word(b,i):return struct.unpack_from("<Q",b,8*i)[0]
def matrix(pages):
    def u(x):return x.to_bytes(8,"little")
    def encode(k,v):return u(len(k))+k+u(len(v))+v
    prefix=b"".join(encode(k,v) for k,v in [
        (b"domain",b"akita/commitment/public-field-stream"),(b"derivation",b"shake256-paged-v1"),
        (b"page_field_elements",u(4096)),(b"seed",u(0xdeadbeefcafebabe)+bytes(24)),(b"field",P.to_bytes(32,"big"))])
    return b"".join(shake_256(prefix+encode(b"page",u(i))).digest(4096*8) for i in range(pages))
def cases():
    for n in (29,28,30):
        for B in (24,1):
            yield n,B,Path(f"c{n}b{B}")

def inputs(n,B,w):
    k=2**(n-22)
    length={28:4*C,29:2*C,30:3*C//2}[n]//k
    h=hashlib.sha256()
    for i in range(B*3):h.update(w[8*i*4*C:8*(i*4*C+C)])
    seal=sha(b"sampled-weight/fixture/v1"+pair(n,B)+sha(Path("cycles").read_bytes())+h.digest())
    indices=[]
    for s in range(k):
        counter=0
        while True:
            x=word(sha(seal+pair(s,counter)),0)
            if x<2**64//length*length:break
            counter+=1
        j=s*length+x%length
        if n>28 and j>=C:j+=C
        indices.append(j)
    return seal,struct.pack(f"<{k}I",*indices)

def attach(d,n):
    setup=Path(f"dense{n}")
    key=(setup/"parameters").read_bytes()
    master=Path("matrix").read_bytes()[:8*word(key,1)]
    st=(d/"statement").read_bytes()
    assert len(st)==32+16*(n+1) and key.count(b"\xab"*32)==1
    aux=key[16:].replace(b"\xab"*32,st[:32])
    buf=key[:16]+master+aux[:-16*(n+1)]+st[32:]
    (d/"layout-0").write_bytes((setup/"layout-0").read_bytes())
    (d/"input").write_bytes(buf)

def add(x,y):return ((x[0]+y[0])%P,(x[1]+y[1])%P)
def sub(x,y):return ((x[0]-y[0])%P,(x[1]-y[1])%P)
def mul(x,y):return ((x[0]*y[0]+2*x[1]*y[1])%P,(x[0]*y[1]+x[1]*y[0])%P)
def scalar(x,t):return (x[0]*t%P,x[1]*t%P)
def ext(b):
    v=list(struct.iter_unpack("<QQ",b))
    assert all(max(a)<P for a in v)
    return v
def eq(j,pt):
    a=(1,0)
    for i,x in enumerate(pt):a=mul(a,x if (j>>i)&1 else sub((1,0),x))
    return a

def verify(d,n,B,w,trace,st):
    seal,ind=inputs(n,B,w)
    assert (d/"seal").read_bytes()==seal and (d/"indices").read_bytes()==ind
    lg=n-22
    k=1<<lg
    j=struct.unpack(f"<{k}I",ind)
    size=B*36*k*8
    assert len(trace)==size+16*(21*B*3+B+1)
    td=trace[:size]
    v=struct.unpack(f"<{size//8}Q",td)
    assert max(v)<=M*2047*(2**32-1)
    for c in range(B):
        for h in range(3):
            a=c*3+h
            for s in range(k):
                x=sum(v[2*((a*6+i)*k+s)+l]<<(11*i+32*l) for i in range(6) for l in range(2))
                assert x%G==word(w,a*4*C+j[s])
    state=sha(seal+td)
    mix=shake_128(state).digest(16*(1+lg+18*B))
    a=ext(mix)
    z,b,alpha=a[0],a[1:1+lg],a[1+lg:]
    wts=[mul(eq(s,b),t) for s in range(k) for t in (sub((1,0),z),z)]
    acc=[]
    for c in range(B):
        u=(0,0)
        for i in range(18):
            f=(0,0)
            for ix,wt in enumerate(wts):f=add(f,scalar(wt,v[(c*18+i)*2*k+ix]))
            u=add(u,mul(alpha[c*18+i],f))
        acc.append(u)
    rand=b""
    for i in range(21):
        buf=trace[size+48*B*i:size+48*B*(i+1)]
        state=sha(state+buf)
        rand+=state[:16]
        r=ext(state[:16])[0]
        rq=mul(r,sub(r,(1,0)))
        terms=ext(buf)
        for c in range(B):
            a,b0,g=terms[3*c:3*c+3]
            assert add(a,b0)==acc[c]
            acc[c]=add(add(a,mul(r,sub(b0,a))),mul(rq,g))
    last=trace[-16*(B+1):]
    factors=ext(last)
    for c in range(B):assert mul(factors[c],factors[-1])==acc[c]
    point=mix[:16]+rand+mix[16:16*(1+lg)]
    assert st==state+point+last[-16:]
    return mix[16*(1+lg):]+point+last

if __name__=="__main__":
    action=sys.argv[1]
    if action=="materialize":
        m=matrix(2048)
        assert sha(m)==Path("matrix.digest").read_bytes()
        Path("matrix").write_bytes(m)
    elif action=="attach":attach(Path(sys.argv[2]),int(sys.argv[3]))
    elif action in ("prep","verify"):
        assert __debug__
        if action=="prep":
            m=matrix(2048)
            Path("matrix.digest").write_bytes(sha(m))
            for n in (28,29,30):
                d=Path(f"dense{n}")
                q=(d/"input").read_bytes()
                cap=8*word(q,1)
                assert m[:cap]==q[16:16+cap]
                (d/"parameters").write_bytes(q[:16]+q[16+cap:])
        with open("responses","rb") as f:
            w=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
            for n,B,d in cases():
                if len(sys.argv)>2 and d.name not in sys.argv[2:]:continue
                if action=="prep":
                    d.mkdir(exist_ok=True)
                    seal,idx=inputs(n,B,w)
                    (d/"seal").write_bytes(seal)
                    (d/"indices").write_bytes(idx)
                    print(d,len(idx)//4,seal.hex())
                else:
                    t=(d/"rounds").read_bytes()
                    st=(d/"statement").read_bytes()
                    (d/"check").write_bytes(verify(d,n,B,w,t,st))
                    for h,k in [(t,0),(t,36*B*8*2**(n-22)),(t,len(t)-1),(st,0),(st,32)]:
                        bad=h[:k]+bytes([h[k]^1])+h[k+1:]
                        try:verify(d,n,B,w,bad if h is t else t,st if h is t else bad)
                        except AssertionError:continue
                        raise ValueError("changed transcript accepted")
                    print(f"{d} dots={B*3*2**(n-22)} checked_rounds={B*21} edits_rejected=5 trace_bytes={len(t)} sha256={sha(t+st).hex()}")
    else:raise ValueError(action)

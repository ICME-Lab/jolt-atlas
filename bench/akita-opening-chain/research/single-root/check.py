"""I0232. Extension arithmetic and independent checks of the dense diagnostic."""
import hashlib,struct,sys,json
from pathlib import Path

P=2**64-59
N=1<<20
M,C,L=373,52,24
T=M+C+L*C
ZERO=(0,0)
ONE=(1,0)
def add(a,b):
    return ((a[0]+b[0])%P,(a[1]+b[1])%P)
def sub(a,b):
    return ((a[0]-b[0])%P,(a[1]-b[1])%P)
def mul(a,b):
    x,y=a
    u,v=b
    return ((x*u+2*y*v)%P,(x*v+y*u)%P)
def dot(a,b):
    t=ZERO
    for x,y in zip(a,b,strict=True):
        t=add(t,mul(x,y))
    return t
def eq(point):
    v=[ONE]
    for r in point:
        w=[mul(x,r) for x in v]
        v=[sub(x,y) for x,y in zip(v,w)]+w
    return v
def evaluate(g,r):
    # g at 0, 1, 2
    a,b,c=g
    d=sub(b,a)
    half=mul(((P+1)//2,0),sub(sub(c,b),d))
    return add(a,mul(r,add(d,mul(sub(r,ONE),half))))
def little(xs):
    return b''.join(struct.pack("<QQ",*x) for x in xs)
def hash256(b):
    return hashlib.sha3_256(b).digest()
def elements(seed,n):
    # Domain-separated reproducible diagnostic. Reject noncanonical draws.
    out=[]
    for i in range(n):
        k=0
        while True:
            a=struct.unpack("<QQ",hashlib.shake_256(seed+struct.pack("<II",i,k)).digest(16))
            if max(a)<P:
                out.append(a)
                break
            k+=1
    return out
def domain(t):
    return b"I0232/373/1024/20/24/v1/"+struct.pack("<I",t)
def tags(t):
    return elements(domain(t)+b"tag",21)
def coefficients(t,s):
    v=elements(domain(t)+b"client"+bytes([s]),20+C)
    return v[:20],v[20:]
def combine(t,y):
    a=tags(t)
    return ([dot(a[:16],y[i:240:15]) for i in range(15)]
            +[dot(a[16:],y[i:360:24]) for i in range(240,264)]
            +[tuple(x) for x in y[360:373]])
def digest(s,msg):
    return hash256(bytes([s])+little(msg))
def bind(state,ds):
    assert len(ds)==L and all(len(h)==32 for h in ds)
    return hash256(state+b''.join(ds))
def draw(state):
    return elements(state,1)[0]
def prepare(record):
    return [[digest(s,m) for s,m in enumerate(row)] for row in
            [[[a] for a in record["anchors"]],*record["rounds"]]]
def accepts(t,s,claim,rounds,proof,y):
    state=domain(t)
    v=tuple(claim)
    if len(y)!=M or len(proof)!=21 or len(rounds)!=20:return False
    point=[]
    for k,local in enumerate([[v],*rounds]):
        ds=proof[k]
        if len(ds)!=L or digest(s,local)!=ds[s]:return False
        state=bind(state,ds)
        if k:
            if add(local[0],local[1])!=v:return False
            r=draw(state)
            v=evaluate(local,r)
            point.append(r)
    z,a=coefficients(t,s)
    factor=ONE
    for x,r in zip(z,point,strict=True):
        factor=mul(factor,add(mul(x,r),mul(sub(ONE,x),sub(ONE,r))))
    return v==mul(dot(combine(t,y),a),factor)

def audit(record):
    t=record["trial"]
    table=prepare(record)
    y=record["model"]
    assert len(y)==M and all(0<=a<P and 0<=b<P for a,b in y)
    for s,anchor in enumerate(record["anchors"]):
        local=[m[s] for m in record["rounds"]]
        assert accepts(t,s,anchor,local,table,y),s
        changed=[g.copy() for g in table]
        changed[7][(s+1)%L]=bytes(32)
        assert not accepts(t,s,anchor,local,changed,y)
        assert not accepts(t,s,add(anchor,ONE),local,table,y)
        assert not accepts(t,s,anchor,local,table,[add(y[0],ONE)]+y[1:])
        changed_local=list(local)
        changed_local[13]=[add(local[13][0],ONE),*local[13][1:]]
        assert not accepts(t,s,anchor,changed_local,table,y)
    return (L,4*L)
if __name__=="__main__":
    for file in sys.argv[1:]:
        trial=json.loads(Path(file).read_text())
        print(trial["trial"],audit(trial))

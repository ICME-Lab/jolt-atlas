"""Check both local sumchecks on a complete synthetic plane with real routes."""
from pathlib import Path
import sys,json,struct,subprocess
import numpy as np
from defer import verify,boundary,r,add,sub,mul,ONE,ZERO
P=r.P
def scalar(x):return (int(x)%P,0)
def times(*args):
    v=ONE
    for a in args:v=mul(v,a)
    return v
def dot(v,w):return r.dot(v,map(scalar,w))
def interpolate(values,x):
    t=ZERO
    for i,v in enumerate(values):
        f=ONE
        a=1
        for j in range(len(values)):
            if j!=i:
                a*=i-j
                f=mul(f,sub(x,scalar(j)))
        t=add(t,times(v,f,scalar(pow(a,-1,P))))
    return t
def check(raw,coins,claim):
    fields=iter(struct.iter_unpack("<QQ",raw))
    for k,x in enumerate(coins):
        d=3 if k<10 else 10
        y=[next(fields) for _ in range(d)]
        y.insert(1,sub(claim,y[0]))
        claim=interpolate(y,x)
    assert next(fields,None) is None
    return claim
exe,pub=map(Path,sys.argv[1:])
base=Path(__file__).resolve().parents[2]/"results"
routes=np.load(base/"maverick-routes/h100/routes.npy",allow_pickle=False)
assert routes.shape==(24,24,1024) and routes.dtype==np.uint8 and routes.max()<128
l,s=1,23
route=routes[l,s]
real=(pub/"rounds.json").is_file()
mode=boundary if real else verify
mode.bind(bytes.fromhex((pub/"pin.txt").read_text()))
record=json.loads((pub/("rounds.json" if real else "rounds0.json")).read_text())
state,q=boundary.point(r.prepare(record))
y=r.combine(0,record["model"])
beta=times(*(mul(x,sub((2,0),x)) for x in q))
a=r.eq(mode.rowpoint() if real else mode.rowpoint(0))
b=r.eq(r.elements(r.domain(0)+b"time",10))
lam=r.eq(r.elements(r.domain(0)+b"layer",6))[2*l+1]
f=r.eq(q[:3]+q[8:15])
h=r.eq(q[3:8]+q[15:])
def weight(offset,plane,width,e):
    family,j=divmod((128*l+e)*width+plane,1024)
    return times(lam,y[offset+family],h[j])
g=[weight(0,4,5,e) for e in range(128)]
d=[weight(15,7,8,e) for e in range(128)]
families={int((128*l+int(e))*5+4)//1024 for e in route}
assert families=={0,1}
coins=r.elements(b"I0239/local-test/v1"+state,20)
# The verifier uses these factorized generators independently of the dense worker.
rng=np.random.default_rng(239)
rt,rf=rng.integers(-31,32,(2,4,1024),dtype="i8")
def masked(w,v):
    vals=[ZERO]*128
    for t,e in enumerate(route):
        vals[e]=add(vals[e],mul(b[t],scalar(v[t])))
    return r.dot(w,vals)
X=mul(dot(f,rf[0]),masked(g,rt[0]))
D=mul(dot(f,rf[1]*rf[2]),masked(d,rt[1]*rt[2]))
A=mul(dot(a,rf[3]),dot(b,rt[3]))
claim=sub(add(X,D),mul(beta,A))
v=np.moveaxis(rt[:,:,None]*rf[:,None,:],0,2)
data=np.zeros((1024,1024,4,2),dtype="<u8")
data[...,0]=v.view("u8")-np.where(v<0,59,0).astype("u8")
src=route.tobytes()+r.little(g+d+f+a+b+[beta]+coins)+data.tobytes()
packet=subprocess.run([exe],input=src,capture_output=True,check=True).stdout
assert len(packet)==2080
lo,hi=r.eq(coins[:10]),r.eq(coins[10:])
x,w,u,z=[mul(dot(hi,v),dot(lo,k)) for v,k in zip(rt,rf,strict=True)]
bits=[dot(hi,(route>>j)&1) for j in range(7)]
def end(bits,x,w,u,z):
    sel=r.eq(bits)
    inside=add(mul(r.dot(sel,g),x),times(r.dot(sel,d),w,u))
    return mul(r.dot(hi,b),sub(mul(r.dot(lo,f),inside),times(beta,r.dot(lo,a),z)))
target=end(bits,x,w,u,z)
assert check(packet,coins,claim)==target
assert r.dot(r.eq(bits),g)!=r.dot(hi,[g[e] for e in route])
for j in range(11):
    reads=bits+[x,w,u,z]
    reads[j]=add(reads[j],ONE)
    assert target!=end(reads[:7],*reads[7:])
for k in range(20):
    i=3*k if k<10 else 30+10*(k-10)
    bad=bytearray(packet)
    bad[16*i]^=1
    assert check(bad,coins,claim)!=target
assert check(packet,coins,add(claim,ONE))!=target
print("model values", "public weights" if real else "synthetic","route layer",2*l+1,"slot",s,
      "experts",len(set(route)),"gate families",len(families))
print("synthetic cells",v.shape[0]*v.shape[1],"rounds",len(coins),"message bytes",len(packet),
      "input reads",len(bits)+4,"mutations rejected",32)
print("composed selector differs from interpolated lookup, accepted",r.hash256(packet).hex())

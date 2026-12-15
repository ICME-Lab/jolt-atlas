"""I0305. Search for wide Q10 decision gaps, then verify the row with integer arithmetic."""
import csv
import hashlib
import math
import sys
from pathlib import Path

import numpy as np

if not __debug__:
    raise RuntimeError("assertions required")
root,out=map(Path,sys.argv[1:])
q10=next(csv.DictReader((out/"qwen.csv").open()))
W=np.vstack([np.memmap(root/f"w{i:02}.i16",mode="r",dtype="<i2",shape=(16384,1024))
             for i in range(28,38)])[:151936]
gain=np.fromfile(root/"model",dtype="<i4",count=1024,offset=28*9216)
assert hashlib.sha256(memoryview(W)).hexdigest()==q10["digest"]
assert hashlib.sha256(memoryview(gain)).hexdigest()==q10["gain"]
top=415051742431549359
C=127*65536+32767
n,m=W.shape
def save(name,fields):
    with (out/name).open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(fields[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(fields)


def blocks():
    for i in range(0,n,1024):
        yield i,W[i:i+1024].astype("i8")


assert (int(np.abs(gain).max())*326)**2*m < 2**63
norm=np.zeros(n,dtype="i8")
mass=np.zeros(n,dtype="i8")
for i,w in blocks():
    norm[i:i+len(w)]=np.square(w*gain).sum(1)
    mass[i:i+len(w)]=np.abs(w).sum(1)
def cap(E):
    vals=[(math.isqrt(int(g)*E)+(int(z)<<23))>>24 for g,z in zip(norm,mass)]
    return max(vals)
assert cap(2**60)==int(q10["energy"])
proven=cap(top)
# A choice of gain-weighted directions. No nearest-neighbor assumption enters verification.
order=np.argsort(-norm,kind="stable")[:96]
anchors=(W[order].astype("f8")*gain).T.copy()
best=[(-1,-1)]*len(order)
for i,w in blocks():
    dist=norm[order]+norm[i:i+len(w),None]-2.0*((w*gain).astype("f8")@anchors)
    for j,k in enumerate(dist.argmax(0)):
        best[j]=max(best[j],(int(dist[k,j]),i+int(k)))
pairs=sorted(set(tuple(sorted((int(i),j))) for i,(_,j) in zip(order,best)))
# Scale continuous clipped linear optimizers, round inward, then recompute q exactly.
def propose(a):
    abs_a=np.abs(a)
    w=abs_a.astype("f8")
    order=np.sort(w)[::-1]
    norm_sq=np.cumsum((order**2)[::-1])[::-1]
    for q in list(range(2,65))+[80,96,128,256,512,1024,2048,4096]:
        h=min(1<<29,(1<<31)//(2*q-1))
        budget=((h+1)**2-4296)//4
        remaining=budget-np.arange(m,dtype="i8")*C**2
        take=np.flatnonzero((remaining>=0)&(norm_sq>0)&(remaining*order**2<=norm_sq*C**2))
        if len(take):
            k=take[0]
            scale=math.sqrt(remaining[k]/norm_sq[k])
            x=np.minimum(w*scale,C).astype("i8")*np.sign(a)
        else:
            x=C*np.sign(a)
        yield x


def normalized(x):
    S=int(x@x)
    h=math.isqrt(4*S+4295)
    q=((1<<31)+h)//(2*h)
    assert int(np.abs(x).max())*q*int(np.abs(gain).max())+(1<<23)<2**63
    y=(x*q*gain+(1<<23))>>24
    return y,S,h,q


winner=None
for i,j in pairs:
    diff=W[i].astype("i8")-W[j]
    for x in propose(diff*gain):
        y,S,h,q=normalized(x)
        obj=int(diff@y)
        if winner is None or obj>winner[0]:
            winner=(obj,i,j,x)
_,i,j,x=winner
np.savetxt(out/"residual.txt",x,fmt="%d")
# Independent replay from the recorded witness, using Python integers for normalization.
values=list(map(int,(out/"residual.txt").read_text().split()))
assert len(values)==m and max(map(abs,values))<=C
def split(z):
    hi=(z+32768)//65536
    lo=z-hi*65536
    assert -32768<=lo<=32767 and -127<=hi<=127
    return lo,hi
S=sum(v*v for v in values)
h=math.isqrt(4*S+4295)
q=((1<<30)+h//2)//h
assert S<=2**56 and S*q*q<=top
Y=[(v*q*int(g)+(1<<23))//(1<<24) for v,g in zip(values,gain)]
assert max(map(abs,Y))<=int(q10["feature_cap"])
for v in values+Y:
    split(v)
assert max(map(abs,Y))*326*m<2**63
scores=np.concatenate([w@np.array(Y,dtype="i8") for _,w in blocks()])
assert abs(scores).max()<=proven
rounded=(scores+512)//1024
w=int(rounded.argmax())
t=int(rounded[w])
gap=t*1024+511-1024*(np.arange(n)<w)-scores
assert 0<=gap.min() and gap[w]<1024 and gap.max()<=2*proven+1023
loser=int(gap.argmax())
for u in (w,loser):
    assert sum(int(z)*v for z,v in zip(W[u],Y))==int(scores[u])
row=dict(upper=proven,upper_gap=2*proven+1023,upper_bits=(2*proven+1023).bit_length(),
         pairs=len(pairs),left=i,right=j,min_x=min(values),max_x=max(values),energy=S,root=h,
         scale=q,min_y=min(Y),max_y=max(Y),winner=w,winning_score=int(scores[w]),round=t,
         loser=loser,losing_score=int(scores[loser]),gap=int(gap.max()),bits=int(gap.max()).bit_length(),
         fails27=int((gap>=2**27).sum()),fails28=int((gap>=2**28).sum()),
         score_sha256=hashlib.sha256(scores.astype("<i8").tobytes()).hexdigest())
save("witness.csv",[row])
print(row)

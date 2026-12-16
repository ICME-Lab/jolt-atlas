"""I0487. Integer obstruction for any cubic with one final rounding."""
from pathlib import Path
from hashlib import sha256
import sys, csv, math
import numpy as np

base=Path(__file__).resolve().parents[2]
out=base/"results/cubic-circle"
src=Path(sys.argv[1])
def read(k,shape,t):return np.memmap(src/k,t,'r',shape=shape)
def write(name,rows):
    with (out/(name+".csv")).open("w") as f:
        w=csv.DictWriter(f,rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
D,H=1024,3072
params=[read(k,(28,D),"<i4") for k in ("pre","pg","pu")]
params.extend(read(k,(28,H,D),"<i2") for k in ("g","u"))
params.append(read("d",(28,D,H),"<i2"))
ref=list(csv.DictReader((base/"results/ffn-gram/weights.csv").open()))
tab=np.fromfile(src/"lookup",dtype="<i4")
assert len(tab)==32769
raw=[]
for k in [1,2,3]:
    v=[(t,int(tab[16384+t*1024])*t,int(tab[16384-t*1024])*(-t)) for t in (3*k,4*k,5*k)]
    m=sum(w*(a-b) for w,(t,a,b) in zip([15,-20,7],v))
    for t,a,b in v:
        raw.append(dict(k=k,t=t,positive=a,negative=b,total=m))
write("ray",raw)
data=[(3,4,15),(3,-4,15),(-3,4,-15),(-3,-4,-15),
      (4,3,-20),(4,-3,-20),(-4,3,20),(-4,-3,20),(5,0,14),(-5,0,-14)]
t,s,weight=np.array(data,dtype="i8").T
energy=(409*t)**2+(409*s)**2+100**2
assert np.all(energy==4192025)
root=1+math.isqrt(4*int(energy[0])+4295)
assert root==4096 and (1<<28)//root==65536
for a in range(4):
    for b in range(4-a):assert weight@(t**a*s**b)==0
assert sum(abs(weight))==168
def label(v):
    idx=(v+32)>>6
    return np.minimum(np.where(idx<-16384,0,np.where(idx>16384,idx,
                tab[np.clip(idx,-16384,16384)+16384])),32768)
def down(z,d):
    hi=z>>23
    lo=z%(1<<23)
    m=int(abs(d).sum(1).max())
    assert max(int(abs(hi).max()),1<<23)*m<2**53
    p=(hi.astype(float)@d.T).astype("i8")
    q=(lo.astype(float)@d.T).astype("i8")
    assert abs(p).max()<2**39
    a=p*(1<<23)+q
    assert abs(a).max()<=2**62
    return (a+2**31)>>32
records=[]
witness=[]
for l in range(28):
    digest=sha256()
    for a in params:digest.update(a[l])
    assert digest.hexdigest()==ref[l]["hash"]
    pre,pg,pu,g,u,d=[a[l].astype("i8") for a in params]
    assert 0<=pre.min()<=pre.max()<=3
    wg=(g<<(pg+pre)).T.copy()
    wu=(u<<(pu+pre)).T.copy()
    assert max(abs(wg).max(),abs(wu).max())<2**26
    panels=[]
    sampled=[]
    maxU=maxG=0
    for a in range(0,D,64):
        ii=np.arange(a,a+64)
        def project(w):
            x,y,z=(w[(ii+j)%D,None,:] for j in range(3))
            return (409*(t[:,None]*x+s[:,None]*y)+100*z).reshape(-1,H)
        G=project(wg)
        U=project(wu)
        maxU=max(maxU,int(abs(U).max()))
        maxG=max(maxG,int(abs(G).max()))
        result=down(U*label(G),d.astype(float)).reshape(-1,10,D)
        panels.append(np.einsum('ijk,j->ik',result,weight))
        sampled.append(result)
    assert maxU<=int(ref[l]["up"]) and maxG<=int(ref[l]["gate"])
    panel=np.vstack(panels)
    i,o=np.unravel_index(abs(panel).argmax(),panel.shape)
    i,o=int(i),int(o)
    y=np.vstack(sampled)[i,:,o]
    # Independent Python integer replay of every selected channel.
    for j,(v,w,c) in enumerate(data):
        z=0
        for h in range(H):
            def inner(b,e):
                return sum(x*(int(b[h,(i+f)%D])<<int(e[(i+f)%D]+pre[(i+f)%D]))
                        for f,x in enumerate([409*v,409*w,100]))
            a=(inner(g,pg)+32)//64
            f=0 if a<-16384 else min(a,32768) if a>16384 else int(tab[a+16384])
            z+=int(d[o,h])*inner(u,pu)*f
        assert (z+2**31)//2**32==y[j]
        witness.append(dict(layer=l,i=i,o=o,t=v,s=w,coefficient=c,numerator=z,output=y[j]))
    assert int(weight@y)==panel[i,o]
    low=np.maximum(0,(abs(panel)-84+167)//168)
    records.append(dict(layer=l,a=i,b=(i+1)%D,c=(i+2)%D,output=o,total=panel[i,o],
          lower=low[i,o],positive=(low>0).sum(),axes=(low.max(1)>0).sum(),
          at1024=(low>=1024).sum(),components=(low.max(0)>0).sum(),columns=(low.max(0)>=1024).sum(),
          median=np.median(low.max(1)),maxG=maxG,maxU=maxU,digest=sha256(panel.astype("<i8")).hexdigest()))
    print(l,panel[i,o],low[i,o],records[-1]['positive'],records[-1]['at1024'],flush=True)
write("witness",witness)
write("layers",records)

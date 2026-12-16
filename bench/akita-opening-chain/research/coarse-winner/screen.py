"""I0485. Exact comparisons of every vocabulary row on p1001."""
import numpy as np
import csv, sys, hashlib, math
from pathlib import Path

base=Path(__file__).resolve().parents[2]
out=base/"results/coarse-winner"
here=Path(sys.argv[1])
k,n,t=1024,151936,1001
p,r,*ids=map(int,np.fromfile(here/"public/request","<u4"))
assert (p,r,len(ids))==(24,t,1025)
seen=np.unique(ids[:-1])
known=np.isin(np.arange(n),seen)
y=np.fromfile(here/"public/state","<i4",k*k).reshape(k,k)[p-1:].astype("i8")
meta=next(csv.DictReader((base/"results/head-images/qwen.csv").open()))
W=np.vstack([np.memmap(here/f"prover/w{j:02}.i16",mode="r",dtype="<i2",shape=(16384,k))
             for j in range(28,38)])[:n]
assert hashlib.sha256(memoryview(W)).hexdigest()==meta["digest"]
assert np.array_equal(np.fromfile(here/"public/hints","<i2",k*k).reshape(k,k),W[ids[:-1]])
peak=int(abs(y).max())
assert len((here/"public/state").read_bytes())==4264188
assert peak<=505680 and k*int(np.maximum(W.max(),-int(W.min())))*peak<2**53
R2=np.einsum("ij,ij->i",W,W,dtype=np.int64)
R=np.array([math.isqrt(int(a)-1)+1 if a else 0 for a in R2])
assert ((R*R>=R2)&((R==0)|((R-1)**2<R2))).all()
def save(name,rows):
    with (out/(name+".csv")).open("w") as f:
        w=csv.DictWriter(f,rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
def pieces():
    for j in range(0,n,2048):
        yield j,W[j:j+2048].astype(float)
def product(a,v):
    return (a@v.T).astype("i8")
profiles=["rounded","integer"]
Y=y.astype(float)
ix=np.arange(t)
mx=np.full((2,t),-2**60,dtype="i8")
win=np.zeros_like(mx)
lowest=np.full_like(mx,2**60)
for j,w in pieces():
    h=product(Y,w)
    for b,z in enumerate([(h+512)//1024,h]):
        m=z.argmax(1)
        zmax=z[ix,m]
        win[b]=np.where(zmax>mx[b],m+j,win[b])
        mx[b]=np.maximum(zmax,mx[b])
        lowest[b]=np.minimum(z.min(1),lowest[b])
np.testing.assert_array_equal(win[0],ids[p:])
A=(W[win]*y).sum(2)
np.testing.assert_array_equal((A[0]+512)//1024,mx[0])
np.testing.assert_array_equal(A[1],mx[1])
top=np.stack([mx[0]*1024+511,mx[1]])
jump=np.array([1024,1])[:,None]
control=[]
for b,mode in enumerate(profiles):
    control.append(dict(mode=mode,pairs=n*t,winning_ids=len(np.unique(win[b])),
        changed=(win[b]!=win[0]).sum(),min_top=top[b].min(),max_top=top[b].max(),
        min_logit=lowest[b].min(),y_peak=peak,y_sha=hashlib.sha256(y.astype("<i4").tobytes()).hexdigest(),
        request_sha=hashlib.sha256((here/"public/request").read_bytes()).hexdigest(),
        known=known.sum(),max_R=R.max()))
save("control",control)
print(control,flush=True)
def grid(scale):
    u=(y+scale[:,None]//2)//scale[:,None]
    E=((y-u*scale[:,None])**2).sum(1)
    e=np.array([(math.isqrt(int(a)-1)//int(s)+1) if a else 0 for a,s in zip(E,scale)])
    assert ((E<=(e*scale)**2)&((e==0)|(E>((e-1)*scale)**2))).all()
    assert e.max()<=16
    return u.astype(float),e
def integers(v): return np.array(v,dtype="i8")
rows=[]
summary=[]
bank={}
def collect(s,which):
    configs=[]
    for b in which:
        scale=s if isinstance(s,np.ndarray) else np.full(t,s)
        u,e=grid(scale)
        gt=top[b]//scale
        lt=(top[b]-jump[b])//scale
        count=np.zeros((7,t),dtype="i8")
        totals=np.zeros(6,dtype="i8")
        configs.append((b,scale,u,e,gt,lt,count,totals))
    for j,w in pieces():
        cols=np.arange(j,j+len(w))
        outside=~known[cols]
        exact=product(Y,w) if len(which)==1 else None
        a=product(configs[0][2],w)
        for b,scale,u,e,gt,lt,count,totals in configs:
            thresh=np.where(cols<win[b,:,None],lt[:,None],gt[:,None])
            g=thresh-a-e[:,None]*R[cols]
            other=cols!=win[b,:,None]
            under=(g<0)&other
            over=(g>=65536)&other
            bad=under|over
            miss=bad&outside
            count[0]+=under.sum(1)
            count[1]+=over.sum(1)
            count[2]+=miss.sum(1)
            count[3]+=(under&outside).sum(1)
            count[4]+=(over&outside).sum(1)
            count[5]=np.maximum(count[5],g.max(1))
            count[6]=np.maximum(count[6],-g.min(1))
            totals[:4]+=integers([bad.any(0).sum(),miss.any(0).sum(),(under&outside).any(0).sum(),
                                  (over&outside).any(0).sum()])
            if exact is not None:
                t0=top[b,:,None]-jump[b,:,None]*(cols<win[b,:,None])
                gap=t0-exact
                assert gap.min()>=0 and gap.max()<2**29
                assert np.all(exact<=scale[:,None]*(a+e[:,None]*R[cols]))
                totals[4]=max(totals[4],gap.max())
                totals[5]+=np.count_nonzero(gap>=1<<24)
    for b,scale,u,e,gt,lt,count,totals in configs:
        low,high,other,ol,oh,plus,minus=count
        bank.setdefault(b,[]).append((scale,low+high,other,ol))
        name=s if len(which)>1 else label
        result=dict(mode=profiles[b],scale=name,u_peak=int(abs(u).max()),e_peak=e.max(),
            low=low.sum(),high=high.sum(),except_ids=totals[0],all_per_pos=(low+high).max(),
            outside_low=ol.sum(),outside_high=oh.sum(),outside_ids=totals[1],
            outside_low_ids=totals[2],outside_high_ids=totals[3],outside_per_pos=other.max(),
            positions_outside=(other>0).sum(),max_check=plus.max(),neg_check=minus.max(),
            exact_max=totals[4],exact_ge24=totals[5])
        summary.append(result)
        print(profiles[b],name,result["low"],result["high"],result["outside_low"],
              result["outside_high"],result["outside_ids"],flush=True)
        for i in range(t):
            rows.append(dict(mode=profiles[b],choice=name,position=i,scale=scale[i],
                e=e[i],winner=win[b,i],score=A[b,i],low=low[i],high=high[i],
                outside_low=ol[i],outside_high=oh[i],max_check=plus[i],neg_check=minus[i]))
scales=[384,512,640,768,896,1024,1280,1536,2048]
for s in scales:
    collect(s,[0,1])
for b in range(2):
    for j,label in [(1,"fewest"),(2,"unknown")]:
        counts=integers([a[j] for a in bank[b][:len(scales)]])
        scale=integers(scales)[counts.argmin(0)]
        collect(scale,[b])
        got=bank[b][-1][j]
        assert np.array_equal(got,counts.min(0))
save("summary",summary)
save("positions",rows)

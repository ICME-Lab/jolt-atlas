"""I0497. Measure the coarsest dyadic partition admitting a common type."""
import math,csv,struct,sys,ctypes as ct
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/"research/attention"))
from measure import tensor
root,lib=map(Path,sys.argv[1:])
out=base/"results/pair-types"
old={(r['case'],int(r['step'])):r for r in csv.DictReader((out.parent/"guarded-norm/steps.csv").open())}
heads={(r['case'],int(r['layer'])):r for r in csv.DictReader((out.parent/"rotary-rectangle/layers.csv").open())}
visit=ct.CDLL(str(lib.resolve())).visit
visit.argtypes=[ct.c_int]+[ct.c_void_p]*4
visit.restype=None
B,b,D=2**16,255,2**24
def save(name,rows):
    with (out/(name+".csv")).open("w") as f:
        w=csv.DictWriter(f,rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
previous={(r['case'],r['tag']):r for r in csv.DictReader((out.parent/"short-pair/counts.csv").open())}
order=[0,255]+[int(f"{i:08b}"[::-1],2) for i in range(1,255)]
codes=np.array([x+256*m for x in order for m in range(8)],dtype="<i4")
assert sorted(codes.tolist())==list(range(2048))
def frame(name,x,pr,stat):
    x=np.ascontiguousarray(x,dtype="<i4")
    visit(x.size//128,*[a.ctypes.data for a in [x,codes,pr,stat]])
def entry(name,tag,p,s):
    data=previous[name,tag]
    rows=int(data["rows"])
    N=rows*64
    split,groups,zeros,sw,fl,edge,byte,costs,checked,_=map(int,p.sum(axis=0))
    leaves=sum(int(v)*(1<<j)for j,v in enumerate(p[:,1]))
    assert N==leaves and groups==rows+split and groups==int(s.sum())
    assert int(p[1,9])==int(data["failed"]) and split==sum(int(v)for v in p[:,0])
    for k,(fail,leaf,zero,switch,flip,a,c,key,exam,_) in enumerate(p.tolist()):
        sizes.append(dict(case=name,tag=tag,width=1<<k,split=fail,leaves=leaf,default=zero,
            swapped=switch,reflect=flip,edge=a,offset=c,key=key,examined=exam))
    for i in np.flatnonzero(s):
        hist.append(dict(case=name,tag=tag,rank=int(i),type=int(codes[i]),uses=int(s[i])))
    estimate=0.
    for i in range(7):
        count=int(p[i,0]+p[i,1])
        if count:
            for f in p[i,:2]:
                if f:estimate+=int(f)*math.log2(count/int(f))
    flags=split+groups-int(p[0,1])
    raw_public=2*split+costs
    counts.append(dict(case=name,tag=tag,rows=rows,pairs=N,nonfree=checked-int(p[0,9]),scarce=int(p[2,9]),
        direct_miss=int(p[1,9]),common=int(p[6,1]),default=int(p[6,2]),groups=groups,splits=split,
        flags=flags,flag_bytes=(flags+7)//8,entropy_bits=round(estimate,3),types=int((s>0).sum()),
        public_codes=costs,public_bytes=(raw_public+7)//8,early_one=N+groups,weighted=groups,
        early_four=N+4*groups,ordinary=3*N,ordinary_with_8=3*N+8*groups))
counts=[];sizes=[];hist=[]
for case in dict.fromkeys(k[0] for k in old):
    here=root/case if case.startswith("p") else root/"pnext"/case
    reg=here if case.startswith("p") else here.parent
    p,r=struct.unpack_from("<II",(here/"request").read_bytes())
    t=p+r-1
    data=np.memmap(here/"hints",mode="r",dtype="<i2")
    x=data[:t*1024].astype("i8").reshape(t,1024)
    data=data[t*1024:]
    gains=np.fromfile(reg/"model","<i4",28*2304+1024).astype("i8")
    prices=np.zeros((2,7,10),dtype="<u8")
    stats=np.zeros((2,2048),dtype="<u8")
    for i in range(57):
        start=(i//2)*2304+(i%2)*1280
        g=gains[start:start+1024]
        S=(x*x).sum(axis=1)
        rt=np.fromiter((math.isqrt(4*int(v)+4295) for v in S),np.int64)[:,None]
        raw=x*g*(((1<<31)+rt)//(2*rt))+D//2
        assert int(abs(raw>>24).max())==int(old[case,i]["Ymax"])
        assert int(((raw&(D-1))==0).sum())==int(old[case,i]["ties"])
        R=raw.reshape(-1,64,2).transpose(0,2,1)&(D-1)
        frame(case,R,prices[0],stats[0])
        if i==56:break
        if i%2==0:
            a=[]
            for _ in range(5):
                w,data,_=tensor(data,t*1024)
                a.append(w)
            Q=np.concatenate(a[:3],axis=1).reshape(t,24,128)
            gg=np.repeat(gains[start+1024:start+1280].reshape(2,128),[16,8],axis=0)
            E=(Q*Q).sum(axis=2)
            root0=np.fromiter((math.isqrt(int(v)*32+4295)for v in E.flat),np.int64).reshape(t,24,1)
            Qraw=Q*gg*(((1<<31)+root0)//(2*root0))+D//2
            assert int(abs(Qraw).max())==int(heads[case,i//2]["raw"])
            frame(case,Qraw&(D-1),prices[1],stats[1])
        else:w,data,_=tensor(data,t*1024)
        x+=w
    assert len(data)==r*(1 if case=="pmax" else 2)
    for tag,u,v in zip(("state","head"),prices,stats,strict=True):entry(case,tag,u,v)
    for f,y in zip(("counts","sizes","types"),(counts,sizes,hist)):save(f,y)
    print(case,[(a["common"],a["groups"]) for a in counts[-2:]],flush=True)

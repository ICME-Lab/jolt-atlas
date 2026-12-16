"""I0496. Original integer trajectories, unweighted remainder images."""
import math,csv,struct,sys,ctypes as ct
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/"research/attention"))
from measure import tensor
root,lib=map(Path,sys.argv[1:])
out=base/"results/short-pair"
old={(r['case'],int(r['step'])):r for r in csv.DictReader((out.parent/"guarded-norm/steps.csv").open())}
heads={(r['case'],int(r['layer'])):r for r in csv.DictReader((out.parent/"rotary-rectangle/layers.csv").open())}
visit=ct.CDLL(str(lib.resolve())).visit
visit.argtypes=[ct.c_int]+[ct.c_void_p]*5
visit.restype=None
B,b,D=2**16,255,2**24
def save(name,rows):
    with (out/(name+".csv")).open("w") as f:
        w=csv.DictWriter(f,rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
def bits(k):return sum(((j&k).bit_count()&1)<<j for j in range(64))
w=np.array([bits(k) for k in sorted(range(64),key=int.bit_count)],dtype="<u8")
rng=np.random.Generator(np.random.PCG64(3554))
w=np.concatenate([w,rng.bit_generator.random_raw(64)])
bank=np.stack([w,~w],axis=1).flatten()
ranks=np.array([(math.comb(64,i)-1).bit_length() for i in range(65)],dtype="<i4")
modes=["plain","global","basis","walsh","bank","cheap","individual"]
def frame(name,x,pr,stat):
    n=x.size//128
    x=np.ascontiguousarray(x,dtype="<i4")
    visit(n,*[a.ctypes.data for a in [x,bank,ranks,pr,stat]])
    assert stat[0]>=n and stat[1]<=pr[-1,0] and stat[1]+stat[2]==pr[0,0],name
def entry(name,tag,p,s):
    rows=int(s[0]);N=rows*64
    assert p[-1,0]==s[1] and p[0,0]+s[7]<=N
    counts.append(dict(case=name,tag=tag,rows=rows,pairs=N,neither=int(s[1]),only_swapped=int(s[2]),
        only_direct=int(s[3]),conflicts=int(s[4]),free=int(s[5]),max_forced=int(s[6]),double=int(s[7]),
        first_boundary=int(s[8]),second_boundary=int(s[9]),failed=int(p[0,0]),rate=int(p[0,0])/N))
    for mode,price in zip(modes,p.tolist(),strict=True):
        n,index,where,payload,clean,switched,flags,extra=price
        total=index+where+payload
        sizes.append(dict(case=name,tag=tag,mode=mode,rows=rows,pairs=N,early=N,ordinary=3*N,
            escaped=n,clean=clean,excess_rows=extra,switched=switched,reoriented=flags,index=index,
            where=where,payload=payload,bits=total,bytes=(total+7)//8))
counts=[];sizes=[]
# Small instances satisfying 2m^2 > (m+1)^2-1.
for m in range(3,7):
    base0=(m+1)**2
    den=base0*(m+1)
    hit=np.zeros((den,den),np.int32)
    for y in range(base0):
        hit[m*y:m*y+base0,y:y+m*base0:m]+=1
    assert hit.max()==2
    assert int((hit==0).sum())==int((hit==2).sum())==(base0-m*m)*(base0-m)*(base0-1)
    for u in range(den):
        for v in range(den):
            low=max(0,(u+m-base0)//m,v-m*(base0-1))
            high=min(base0-1,u//m,v)
            assert bool(low+(v-low)%m<=high)==bool(hit[u,v])
for case in dict.fromkeys(k[0] for k in old):
    here=root/case if case.startswith("p") else root/"pnext"/case
    reg=here if case.startswith("p") else here.parent
    p,r=struct.unpack_from("<II",(here/"request").read_bytes())
    t=p+r-1
    data=np.memmap(here/"hints",mode="r",dtype="<i2")
    x=data[:t*1024].astype("i8").reshape(t,1024)
    data=data[t*1024:]
    gains=np.fromfile(reg/"model","<i4",28*2304+1024).astype("i8")
    prices=np.zeros((2,len(modes),8),dtype="<u8")
    stats=np.zeros((2,10),dtype="<u8")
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
    assert int(stats[0,0])==t*57*8 and int(stats[1,0])==t*28*24
    for tag,u,v in zip(("state","head"),prices,stats,strict=True):entry(case,tag,u,v)
    for f,y in zip(("counts","prices"),(counts,sizes)):save(f,y)
    print(case,[(a["failed"],a["neither"]) for a in counts[-2:]],flush=True)

"""I0491. Probe all signed Q10 state and normalization planes with short filters."""
import csv,sys,struct,hashlib,math,ctypes as ct
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/"research/attention"))
from measure import tensor
root,lib=map(Path,sys.argv[1:])
out=base/"results/short-rectangle"
old={(r["case"],int(r["step"])):r for r in csv.DictReader((out.parent/"guarded-norm/steps.csv").open())}
test=ct.CDLL(str(lib.resolve())).probe
test.argtypes=[ct.c_int]*6+[ct.c_uint64]*2+[ct.c_void_p]*4
test.restype=None
P=2**64-59
D=65536
K=(2**27-1-127*D)//4
assert K==31473663 and 1024*(4*K+127*D)**2<P
def save(name,rows):
    with (out/(name+".csv")).open("w") as f:
        w=csv.DictWriter(f,rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
def seed(s):return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8],"little")
def weight(n,e):return next(w for w in range(1,n+1) if math.comb(n,w)>=2**e)
grid=[(258,129,0,0)]+[(b,c,weight(b,258),weight(c,129)) for b,c in [(512,384),(2048,384),(4096,258)]]
def peak(a):return int(abs(a).max())
rows=[]
def measure(case,i,mode,x):
    m,n=x.shape
    high=(x+32768)//D
    low=x-high*D
    past=old[case,i]
    count=int(np.count_nonzero(high))
    assert peak(x)==int(past[mode+"max"]) and count==int(past[mode+"high"])
    assert peak(high)<=127 and peak(low)<=32768 and m<=1024 and n==1024
    mass2=int((low*low).sum())
    key=f"ShortRectangle/{case}/{i}/{mode}"
    rng=np.random.Generator(np.random.PCG64(seed(key)))
    sign=lambda n:np.where(rng.integers(0,2,n),1,-1)
    signed=np.ascontiguousarray((sign(m)[:,None]*low*sign(n)).T,dtype="<i4")
    for b,c,f,g in grid:
        name=key+f"/{b}/{c}"
        coeff=np.zeros(b+c-1,dtype="<i8")
        adds=np.zeros(2,dtype="<i8")
        check=np.zeros(1,dtype="<u8")
        z=seed(name+"/point")%P
        test(m,n,b,c,f,g,seed(name),z,*(v.ctypes.data for v in [signed,coeff,adds,check]))
        target=0
        for v in reversed(coeff.tolist()):target=(target*z+v)%P
        assert target==int(check[0])
        ix=int(abs(coeff).argmax())
        top=abs(int(coeff[ix]))
        if f:assert (int(adds[0]),int(adds[1]))==(m*n*g,m*c*f)
        rows.append(dict(case=case,step=i,family=mode,rows=m,sites=m*n,high=count,
            low_ss=mass2,b=b,c=c,wf=f,wg=g,inner=int(adds[0]),outer=int(adds[1]),
            peak=top,where=ix,passes=int(top<=K),ratio=top/math.sqrt(mass2),
            digest=hashlib.sha256(coeff).hexdigest()))
for case in dict.fromkeys(k[0] for k in old):
    here=root/case if case.startswith("p") else root/"pnext"/case
    model=here/"model" if case.startswith("p") else here.parent/"model"
    p,r=struct.unpack_from("<II",(here/"request").read_bytes())
    t=p+r-1
    gain=np.fromfile(model,"<i4",28*2304+1024).astype(np.int64)
    data=np.memmap(here/"hints",mode="r",dtype="<i2")
    x=data[:t*1024].astype(np.int64).reshape(t,1024)
    data=data[t*1024:]
    for i in range(57):
        start=i//2*2304+i%2*1280
        g=gain[start:start+1024]
        s=(x*x).sum(axis=1)
        assert int(s.max())<=2**56
        h=np.fromiter(map(math.isqrt,4*s+4295),np.int64)[:,None]
        y=(x*(((1<<31)+h)//(2*h))*g+(1<<23))//(1<<24)
        measure(case,i,"X",x)
        measure(case,i,"Y",y)
        if i<56:
            for _ in range(5 if i%2==0 else 1):
                w,data,_=tensor(data,t*1024)
            x+=w
    assert len(data)==r*(1 if case=="pmax" else 2)
    print(case,[(b,sum(x["passes"] for x in rows if x["case"]==case and x["b"]==b)) for b,c,f,g in grid],flush=True)
    save("coefficients",rows)
summary=[]
for case in list(dict.fromkeys(k[0] for k in old))+["all"]:
    for family in ["X","Y","both"]:
        for b,c,f,g in grid:
            group=[r for r in rows if (case=="all" or case==r["case"]) and r["b"]==b
                   and (family=="both" or family==r["family"])]
            kept=[r for r in group if r["passes"]]
            sites=sum(r["sites"] for r in group)
            costs=sum(r["inner"]+r["outer"] for r in group)
            savings=sum(r["sites"] for r in kept)
            summary.append(dict(case=case,family=family,b=b,c=c,wf=f,wg=g,planes=len(group),
                passed=len(kept),sites=sites,saved=savings,fraction=savings/sites,
                terms=costs,per_site=costs/sites,per_saved=costs/savings if savings else "",
                bytes=4*(b+c-1)*len(kept),peak=max(r["peak"] for r in group),
                typical=float(np.median([r["ratio"] for r in group]))))
save("summary",summary)

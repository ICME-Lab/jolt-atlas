"""I0311. One public feature point, two independently validated opening paths."""
import csv
import math
import subprocess
import sys
from pathlib import Path

if not __debug__:
    raise RuntimeError("assertions required")
uniform,forced,out=map(Path,sys.argv[1:])
prior=Path(__file__).resolve().parents[2]/"results"
out.mkdir(parents=True,exist_ok=True)
p=2**64-59


def save(name,rows):
    if rows:
        with (out/(name+".csv")).open("w") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


def depth(n,b):
    d=1
    while b**d<2*n+1:
        d+=1
    return d


def envelope(W,b):
    c=b//2
    d,e=depth(W,b),depth((p-1)//2,b)
    R=1<<(d+e-2).bit_length()
    assert d<=e and e+d-1<=R
    assert all((1+pow(b,1<<i,p))%p for i in range(R.bit_length()-1))
    top=0
    for v in range(W+1):
        z=v
        cost=0
        for i in range(d):
            t=(z+c)//b
            a=z-b*t
            assert abs(a)<=c
            z=t
            cost+=abs(a)
        assert not z
        top=max(top,cost)
    return dict(radix=b,weight=d,input=e,R=R,terms=d*e,peak_mass=top,max_m=32767//(c*top))


def catalog(pinned,bits,n,count):
    key=(pinned,bits,n,count)
    if key not in cache:
        assert 0<n<=30
        proc=subprocess.run([forced if pinned else uniform,str(bits),str(n),str(count)],
                            text=True,capture_output=True,timeout=1200)
        if proc.returncode:
            refused.append(dict(pinned=pinned,bits=bits,n=n,count=count,reason=proc.stderr.splitlines()[-1][:180]))
            save("refused",refused)
            cache[key]=None
            return None
        row,=csv.reader(proc.stdout.splitlines())
        assert row[:4]==["trace","1",str(n),str(count)]
        cols="digits partials packed images responses first recursive setup commitment_B payload_B catalog_B".split()
        u=dict(zip(cols,map(int,row[4:-1]),strict=True))
        w,D,S,P,H,d,b,h,a,c=map(int,row[-1].split("/"))
        assert w==count and D*P*H==1<<n
        assert u["digits"]==count*(1<<n)*d and u["images"]==w*D*H*h
        if pinned:
            assert d==1 and b==16
        rec=dict(index=len(ok),pinned=pinned,bits=bits,n=n,count=count,D=D,P=P,H=H,h=h,
                 **u,geometry=row[-1])
        ok.append(rec)
        cache[key]=rec
        save("catalog",ok)
    return cache[key]


def screen(name,N,l,W,bits):
    total=N<<l
    options=[envelope(W,b) for b in range(3,260,2)]
    assert all(row["max_m"]<1<<l for row in options)
    base=catalog(0,bits,l,N)
    assert base
    for g in range(l+1):
        m=1<<g
        choices=[r for r in options if m<=r["max_m"]]
        if not choices:
            break
        r=min(choices,key=lambda t:(t["R"],t["terms"],t["radix"]))
        R=r["R"]
        width=l-g+R.bit_length()-1
        unit=dict(name=name,panels=N,log=l,weights=total,m=m,rows=total//m,
                  **r,W_B=2*total,Z_B=4*total*R//m,
                  products=2*total*r["terms"],transform=2*total*(r["input"]+r["weight"]-1))
        logical.append(unit)
        # Necessary condition before querying a catalog.
        if 2*R>=m:
            continue
        Z=catalog(1,16,width,2*N)
        if Z is None:
            continue
        D,P,H,h=(Z[k] for k in ("D","P","H","h"))
        assert D%R==0 and unit["Z_B"]==2*Z["digits"]
        z=8*Z["images"]
        T=8*D*h*m*N*H
        q=(h-1).bit_length()
        tlog=g+(D*H).bit_length()-1+q
        padded=8*(N<<tlog)
        assert padded>=T and T*P==8*total*h*R
        assert (2*R*P+4*h*R*m<P*m)==(unit["Z_B"]+T<unit["W_B"])
        pre=dict(**unit,baseline=base["index"],output=Z["index"],T_B=T,Tpad_B=padded,
                 total_B=unit["Z_B"]+padded,sent_B=z,tlog=tlog)
        priced.append(pre)
        save("budget",priced)
        if tlog>30 or padded+unit["Z_B"]>=unit["W_B"]:
            print("excluded at storage",name,m,tlog,flush=True)
            continue
        reg=catalog(0,16,tlog,4*N)
        if reg is None:
            continue
        assert 2*(1<<reg["n"])*reg["count"]==padded
        data=dict(**pre,registration=reg["index"])
        for k in ("digits","first","recursive","setup","payload_B","commitment_B","images","partials","responses"):
            data[k+"_W"]=base[k]
            data[k+"_pair"]=Z[k]+reg[k]
        # Explicit t is additional communication. The verifier can reconstruct the product root.
        data["packet_B"]=z+data["payload_B_pair"]
        data["online_reconstruction"]=m*Z["images"]*r["input"]
        results.append(data)
        save("pair",results)
        print("admitted",name,m,unit["Z_B"],padded,data["first_pair"],z,flush=True)
    save("logical",logical)


cache,ok,refused,logical,priced,results={},[],[],[],[],[]
with (prior/"direct-bins/groups.csv").open() as f:
    qwen=next(csv.DictReader(f))
with (prior/"single-root/control.log").open() as f:
    anchor=list(map(int,f.readline().split(",")))
assert (int(qwen["variables"]),int(qwen["claims"]))==(24,36)
assert anchor[:2]==[30,373]
screen("qwen",36,24,1264,12)
screen("maverick",373,30,4096,13)
direct=cache[0,13,30,373]
with (prior/"layer-groups/plans.csv").open() as f:
    old=next(csv.DictReader(f))
assert (old["group"],int(old["n"]),int(old["polys"]))==("head",30,373)
for k in "digits partials packed images responses first recursive setup commitment_B payload_B".split():
    assert direct[k]==int(old[k]),(k,direct[k],old[k])
assert direct["geometry"]==old["geometry"]
# Family names differ between the packed trace and the earlier layer-group drivers.
assert direct["catalog_B"]-len("atlas_trace_pool")==int(old["catalog_B"])-len("atlas_roomy_w13")
print("Total",len(ok),"declines",len(refused),"pairs",len(results))
